import logging
from dataclasses import dataclass
from pdb import set_trace as st

import torch
import torch.nn.functional as F
from tevatron.tmrl.src.utils import (
    allen_relation_class_id,
    temporal_query_type_class_id,
)
from tevatron.retriever.collator import TrainCollator

logger = logging.getLogger(__name__)


@dataclass
class TemporalReconCollator(TrainCollator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_max_length = kwargs.get('max_temporal_length', 16) + 1
        self.add_cls = kwargs.get('add_cls', False)

    def __call__(self, features):
        """
        Collate function for training.
        :param features: list of (query, passages) tuples
        :return: tokenized query_ids, passage_ids
        """
        if len(features[0]) != 3:
            all_queries = [f[0][0] for f in features]
            all_passages = [p[0] for f in features for p in f[1]]
            q_collated = self.tokenizer(
                all_queries,
                padding=True,
                truncation=True,
                max_length=(
                    self.data_args.query_max_len - 1
                    if self.data_args.append_eos_token
                    else self.data_args.query_max_len
                ),
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_attention_mask=True,
                return_tensors="pt",
                return_token_type_ids=False,
                add_special_tokens=True,
                padding_side=self.data_args.padding_side,
            )
            d_collated = self.tokenizer(
                all_passages,
                padding=True,
                truncation=True,
                max_length=(
                    self.data_args.passage_max_len - 1
                    if self.data_args.append_eos_token
                    else self.data_args.passage_max_len
                ),
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_attention_mask=True,
                return_tensors="pt",
                return_token_type_ids=False,
                add_special_tokens=True,
                padding_side=self.data_args.padding_side,
            )

            return q_collated, d_collated

        all_query_list_str = [f[0] for f in features]
        all_query_temporal_list_list_str = [f[1] for f in features]

        all_passages_str = []
        all_passages_temporal_list_list_str = []

        for f in features:
            for p in f[2]:
                all_passages_str.append(p[0])
                all_passages_temporal_list_list_str.append(p[1])

        query_char_spans_list, query_span_counts_list = self.get_temporal_char_spans(
            all_query_list_str, all_query_temporal_list_list_str
        )

        passage_char_spans_list, passage_span_counts_list = (
            self.get_temporal_char_spans(
                all_passages_str, all_passages_temporal_list_list_str
            )
        )

        # Process the query side
        q_collated_list = self.tokenizer(
            all_query_list_str,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.query_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.query_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            return_offsets_mapping=True,
            padding_side=self.data_args.padding_side,
        )
        
        # Process the query side
        qt = [x for xs in all_query_temporal_list_list_str for x in (xs if xs != [] else [""])]
        
        if qt != []:
            qt_collated_list = self.tokenizer(
                qt,
                padding=True,
                truncation=True,
                max_length=16,
                return_attention_mask=True,
                return_token_type_ids=False,
                add_special_tokens=True,
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_tensors="pt",
                return_offsets_mapping=False,
                padding_side=self.data_args.padding_side,
            )
        else:
            qt_collated_list = []

        # Process the passage side
        p_collated_list = self.tokenizer(
            all_passages_str,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.passage_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.passage_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            return_offsets_mapping=True,  # Step 2: Tokenize with offset mapping
            padding_side=self.data_args.padding_side,
        )
        
        pt = [x for xs in all_passages_temporal_list_list_str for x in (xs if xs != [] else [""])]
        
        if pt != []:
            pt_collated_list = self.tokenizer(
                pt,
                padding=True,
                truncation=True,
                max_length=16,
                return_attention_mask=True,
                return_token_type_ids=False,
                add_special_tokens=True,
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_tensors="pt",
                return_offsets_mapping=False,
                padding_side=self.data_args.padding_side,
            )
        else:
            pt_collated_list = []

        # Step 3: Map char spans to token spans
        # Including Spans for extracting the corresponding temporal tokens and Labels for reconstruction loss
        query_temporal_token_spans_list, query_temporal_tokens_input_ids_list = (
            self.get_temporal_token_spans(
                query_char_spans_list,
                query_span_counts_list,
                q_collated_list,
                is_passage=False,
            )
        )

        passage_temporal_token_spans_list, passage_temporal_tokens_input_ids_list = (
            self.get_temporal_token_spans(
                passage_char_spans_list,
                passage_span_counts_list,
                p_collated_list,
                is_passage=True,
            )
        )

        q_collated_list.pop("offset_mapping", None)  # Remove offset mapping
        p_collated_list.pop("offset_mapping", None)  # Remove offset mapping


        return (
            q_collated_list,
            qt_collated_list,
            query_temporal_token_spans_list,
            query_temporal_tokens_input_ids_list,
        ), (
            p_collated_list,
            pt_collated_list,
            passage_temporal_token_spans_list,
            passage_temporal_tokens_input_ids_list,
            [], []
        )

    def get_temporal_token_spans(
        self,
        passage_char_spans_list,
        passage_span_counts_list,
        d_collated,
        num_neg=2,
        is_passage=False,
    ):
        temporal_token_spans = []
        temporal_tokens_input_ids = []
        char_span_cursor = 0

        token_input_ids = []
        for ix, num_spans in enumerate(passage_span_counts_list):
            offsets = d_collated["offset_mapping"][ix]
            input_ids = d_collated["input_ids"][ix]
            token_spans = []

            for _ in range(num_spans):
                char_start, char_end = passage_char_spans_list[char_span_cursor]
                token_indices = [
                    i
                    for i, (s, e) in enumerate(offsets)
                    if s != 0 or e != 0  # skip special tokens
                    if e > char_start and s < char_end
                ]

                if token_indices:
                    token_spans.append((token_indices[0], token_indices[-1]))
                    _token_input_ids = input_ids[token_indices]
                    token_input_ids.append(
                        F.pad(
                            _token_input_ids,
                            (0, self.temporal_max_length - len(_token_input_ids)),
                            value=0,
                        )
                    )
                char_span_cursor += 1

            temporal_token_spans.append(token_spans)

            if not is_passage:
                temporal_tokens_input_ids.append(token_input_ids)
                token_input_ids = []
            elif is_passage and (ix + 1) % num_neg == 0:
                temporal_tokens_input_ids.append(token_input_ids)
                token_input_ids = []
        
        if len(token_input_ids) > 0:
            temporal_tokens_input_ids.append(token_input_ids)

        return temporal_token_spans, temporal_tokens_input_ids

    def get_temporal_char_spans(
        self, all_passages_str, all_passages_temporal_list_list_str
    ):
        passage_char_spans_list = []  # flat list of (start_char, end_char) per passage
        passage_span_counts_list = [] # how many spans per passage, to reconstruct later
        # Step 1: Collect passages and raw char spans
        for passage, passage_temporal in zip(
            all_passages_str, all_passages_temporal_list_list_str
        ):
            curr_spans = []
            passage = passage.lower()
            for t in passage_temporal:
                start = passage.find(
                    t.lower()
                )  # There are cases where the extracted temporal expressions are in upper case and the passage is in lower case
                if start != -1:
                    curr_spans.append((start, start + len(t)))

            passage_char_spans_list.extend(curr_spans)
            passage_span_counts_list.append(len(curr_spans))
        return passage_char_spans_list, passage_span_counts_list


@dataclass
class TempRetrieverCollator(TrainCollator):
    def __call__(self, features):
        """
        Collate function for training.
        :param features: list of (query, passages) tuples
        :return: tokenized query_ids, passage_ids
        """
        if len(features[0]) != 3:
            all_queries = [f[0] for f in features]
            all_passages = []
            for f in features:
                all_passages.extend(f[1])
            all_queries = [q[0] for q in all_queries]
            all_passages = [p[0] for p in all_passages]
            q_collated = self.tokenizer(
                all_queries,
                padding=True,
                truncation=True,
                max_length=(
                    self.data_args.query_max_len - 1
                    if self.data_args.append_eos_token
                    else self.data_args.query_max_len
                ),
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_attention_mask=True,
                return_tensors="pt",
                return_token_type_ids=False,
                add_special_tokens=True,
                padding_side=self.data_args.padding_side,
            )
            d_collated = self.tokenizer(
                all_passages,
                padding=True,
                truncation=True,
                max_length=(
                    self.data_args.passage_max_len - 1
                    if self.data_args.append_eos_token
                    else self.data_args.passage_max_len
                ),
                pad_to_multiple_of=self.data_args.pad_to_multiple_of,
                return_attention_mask=True,
                return_tensors="pt",
                return_token_type_ids=False,
                add_special_tokens=True,
                padding_side=self.data_args.padding_side,
            )

            return q_collated, d_collated

        all_query_list_str = [f[0] for f in features]
        all_query_temporal_list_list_str = [f[1] for f in features]

        all_passages_list_list_tuple = [f[2] for f in features]

        all_passages_str = []
        all_passages_temporal_list_list_str = []

        for i in all_passages_list_list_tuple:
            for j in i:
                all_passages_str.append(j[0])
                all_passages_temporal_list_list_str.append(j[1])

        # Process the query side
        q_collated_list = self.tokenizer(
            all_query_list_str,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.query_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.query_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            padding_side=self.data_args.padding_side,
        )

        qt_list = []
        for xs in all_query_temporal_list_list_str:
            if len(xs) > 1:
                qt_list.append(", ".join(xs))
            elif len(xs) == 1:
                qt_list.append(xs[0])
            else:
                qt_list.append("")

        qt_collated_list = self.tokenizer(
            qt_list,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.query_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.query_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            padding_side=self.data_args.padding_side,
        )

        pt_list = []
        for xs in all_passages_temporal_list_list_str:
            if len(xs) > 1:
                pt_list.append(", ".join(xs))
            elif len(xs) == 1:
                pt_list.append(xs[0])
            else:
                pt_list.append("")

        # Process the passage side
        p_collated_list = self.tokenizer(
            all_passages_str,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.passage_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.passage_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            padding_side=self.data_args.padding_side,
        )

        pt_collated_list = self.tokenizer(
            pt_list,
            padding=True,
            truncation=True,
            max_length=(
                self.data_args.query_max_len - 1
                if self.data_args.append_eos_token
                else self.data_args.query_max_len
            ),
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=True,
            pad_to_multiple_of=self.data_args.pad_to_multiple_of,
            return_tensors="pt",
            padding_side=self.data_args.padding_side,
        )

        return (
            q_collated_list,
            qt_collated_list,
        ), (
            p_collated_list,
            pt_collated_list,
        )