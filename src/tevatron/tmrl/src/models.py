import json
import logging
import os
from dataclasses import dataclass
from pdb import set_trace as st
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tevatron.tmrl.src.losses import (
    DistillLoss,
    LinearCKALoss,
    PairwiseSimilarityLoss,
    RankLoss,
    ReconstructionLoss,
    TopKPairwiseSimilarityLoss,
)
from tevatron.tmrl.src.utils import norm
from tevatron.retriever.driver.encode import EncoderOutput
from tevatron.retriever.modeling.dense import DenseModel as TevatronDenseModel
from torch import Tensor
from transformers.activations import ACT2FN
from transformers.utils.generic import ModelOutput

logger = logging.getLogger(__name__)

@dataclass
class TempRetrieverEncoderOutput(ModelOutput):
    q_reps: Optional[Tensor] = None
    p_reps: Optional[Tensor] = None
    qt_reps: Optional[Tensor] = None
    pt_reps: Optional[Tensor] = None
    loss: Optional[Tensor] = None
    scores: Optional[Tensor] = None


class DenseModel(TevatronDenseModel):
    def forward(
        self, query: Dict[str, Tensor] = None, passage: Dict[str, Tensor] = None
    ):
        q_reps = self.encode_query(query) if query else None
        p_reps = self.encode_passage(passage) if passage else None

        # for training
        if self.training:
            if self.is_ddp:
                q_reps = self._dist_gather_tensor(q_reps)
                p_reps = self._dist_gather_tensor(p_reps)

            scores = self.compute_similarity(q_reps, p_reps)
            scores = scores.view(q_reps.size(0), -1)

            target = torch.arange(

                scores.size(0), device=scores.device, dtype=torch.long
            )
            target = target * (p_reps.size(0) // q_reps.size(0))

            loss = self.compute_loss(scores / self.temperature, target)
            
            losses = {
                "loss": loss,
                "loss_semantic_768": loss.clone().detach(),
            }
            return losses
        # for eval
        else:
            scores = self.compute_similarity(q_reps, p_reps)
            loss = None
            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=q_reps,
                p_reps=p_reps,
            )


class PredictionHeadTransform(nn.Module):
    def __init__(self, config, temporal_dim=64, use_residual=False):
        super().__init__()
        self.temporal_dim = temporal_dim
        self.use_residual = use_residual
        
        self.dense = nn.Linear(config.hidden_size, temporal_dim)
        if self.use_residual:
            self.residual_proj = nn.Linear(config.hidden_size, config.hidden_size)
        
        if hasattr(config, "hidden_act"):
            self.transform_act_fn = ACT2FN[config.hidden_act]
        elif hasattr(config, "activation_function"):
            # For nomic-ai/nomic-embed-text-v1.5
            if config.activation_function == "swiglu":
                self.transform_act_fn = ACT2FN["silu"]
        else:
            self.transform_act_fn = config.hidden_act

        print(f"The adaptor uses {self.transform_act_fn} activation")
        
        if hasattr(config, "layer_norm_eps"):
            self.LayerNorm = nn.LayerNorm(temporal_dim, eps=config.layer_norm_eps)
        elif hasattr(config, "layer_norm_epsilon"):
            # nomic-ai/nomic-embed-text-v1.5
            self.LayerNorm = nn.LayerNorm(temporal_dim, eps=config.layer_norm_epsilon)
        elif hasattr(config, "rms_norm_eps"):
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
            self.LayerNorm = Qwen3RMSNorm(temporal_dim, eps=config.rms_norm_eps)
        
        print(f"The adaptor uses {self.LayerNorm} normalization")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            hidden_states = hidden_states + self.residual_proj(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        return hidden_states


class TemporalProjector(nn.Module):
    """
    Copy from modeling_bert.py's BertLM PredictionHead
    """
    def __init__(self, config, temporal_dim=64, reconstruction=False, use_residual=False):
        super().__init__()
        self.transform = PredictionHeadTransform(config, temporal_dim, use_residual=use_residual)
        self.reconstruction = reconstruction

        # The output weights are the same as the input embeddings, but there is
        # an output-only bias for each token.
        if reconstruction:
            self.decoder = nn.Linear(temporal_dim, config.vocab_size, bias=False)

            self.bias = nn.Parameter(torch.zeros(config.vocab_size))

            # Need a link between the two variables so that the bias is correctly resized with `resize_token_embeddings`
            self.decoder.bias = self.bias
        else:
            self.decoder = nn.Linear(temporal_dim, temporal_dim, bias=False)

    def _tie_weights(self):
        self.decoder.bias = self.bias

    def forward(self, hidden_states):
        temporal_hidden_states = self.transform(hidden_states)  
        if self.reconstruction:
            hidden_states = self.decoder(temporal_hidden_states)
            return temporal_hidden_states, hidden_states
        else:
            temporal_hidden_states = self.decoder(temporal_hidden_states)
            return temporal_hidden_states, None


class NaiveTemporal(DenseModel):
    def __init__(self, *args, **kwargs):
        super(NaiveTemporal, self).__init__(*args, **kwargs)

        if self.training_args:
            self.matryoshka_dim_list = sorted(self.training_args.matryoshka_dim_list, reverse=True)
            self.matryoshka_dim = self.training_args.matryoshka_dim
            self.temporal = self.training_args.temporal
            self.temporal_dim = self.training_args.temporal_dim
            self.max_temporal_length = self.training_args.max_temporal_length + 1
            self.temporal_reconstruction = self.training_args.temporal_reconstruction
            self.filter_false_negatives = self.training_args.filter_false_negatives
            self.qt = self.training_args.qt
            self.pt = self.training_args.pt
            self.qt_recon = self.training_args.qt_recon
            self.pt_recon = self.training_args.pt_recon
            self.distillation = self.training_args.distillation
            self.l2_reg = self.training_args.l2_reg
            self.cka_reg = self.training_args.cka_reg

            self.truncated_normalize = self.training_args.truncated_normalize
            self.filter_false_negatives = self.training_args.filter_false_negatives
            self.kl_loss: nn.KLDivLoss = None
            if self.training_args is not None and self.training_args.kl_loss:
                self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    @torch.no_grad()
    def _get_base_model_embeddings(self, query, passage):
        self.base_model.eval()
        q_reps_base = self.base_model(**query, return_dict=True).last_hidden_state
        q_reps_base = self._pooling(q_reps_base, query["attention_mask"])

        p_reps_base = self.base_model(**passage, return_dict=True).last_hidden_state
        p_reps_base = self._pooling(p_reps_base, passage["attention_mask"])

        return q_reps_base, p_reps_base

    def compute_loss(self, scores, target):
        return self.cross_entropy(scores, target)

    def forward(
        self,
        query: Dict[str, Tensor] = None,
        passage: Dict[str, Tensor] = None,
    ):
        q_reps = self.encode_query(query) if query else None
        p_reps = self.encode_passage(passage) if passage else None

        # for inference
        if q_reps is None or p_reps is None:
            return EncoderOutput(q_reps=q_reps, p_reps=p_reps)

        # for training
        if self.training:
            scores = self.compute_similarity(q_reps, p_reps)
            scores = scores.view(q_reps.size(0), -1)

            target = torch.arange(
                scores.size(0), device=scores.device, dtype=torch.long
            )
            target = target * (p_reps.size(0) // q_reps.size(0))

            loss = self.compute_loss(scores / self.temperature, target)

            losses = {"loss": loss}
            return losses
        # for eval
        else:
            scores = self.compute_similarity(q_reps, p_reps)
            loss = None
            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=q_reps,
                p_reps=p_reps,
            )

    def _calc_kl_loss(self, q_reps_base, p_reps_base, q_reps_trunc, p_reps_trunc):
        kl_loss = self.kl_loss(
            F.log_softmax(q_reps_trunc, dim=1), 
            F.softmax(q_reps_base, dim=1),
        ) + self.kl_loss(
            F.log_softmax(p_reps_trunc, dim=1), 
            F.softmax(p_reps_base, dim=1),
        )
        return kl_loss

    def get_index_and_masks(self, num_neg, scores_semantic):
        # The positive passages
        target = torch.arange(
            scores_semantic.size(0),
            device=scores_semantic.device,
            dtype=torch.long,
        )
        target = target * num_neg

        # A mask to filter out the positive and annotated negatives
        no_filter_mask = torch.stack(
            [
                torch.arange(
                    x,
                    x + num_neg,
                    device=scores_semantic.device,
                    dtype=torch.long,
                )
                for x in target
            ]
        )
        row_idx = torch.arange(
            scores_semantic.size(0), device=scores_semantic.device
        )

        return target,row_idx, no_filter_mask

    def mask_inbatch_negative_percentile(self, scores_semantic, target, row_idx, no_filter_mask=None, percentile=0.95):
        semantic_thresholds = scores_semantic[row_idx, target] * percentile  # shape: [B]

        mask = scores_semantic > semantic_thresholds.unsqueeze(1)  # Mask out those greater than the threshold
        if no_filter_mask is not None:
            mask[row_idx.unsqueeze(1), no_filter_mask] = False  # type: ignore # don't mask the positive and annotated negatives, only consider the other in-batch negatives

        # Apply the mask
        scores_semantic = scores_semantic.masked_fill(mask, float('-inf'))
        return scores_semantic


class TemporalProjectorReconstruction(NaiveTemporal):
    def __init__(self, *args, **kwargs):
        super(TemporalProjectorReconstruction, self).__init__(*args, **kwargs)

        self.add_cls = self.training_args.add_cls
        self.use_residual = self.training_args.use_residual
        self.detach_temporal = self.training_args.detach_temporal
        self.distillation = self.training_args.distillation

        if self.temporal or self.temporal_reconstruction:
            self.temporal_projector = TemporalProjector(
                self.config, self.temporal_dim, reconstruction=self.temporal_reconstruction, use_residual=self.use_residual
            )
        else:
            self.temporal_projector = nn.Identity()
        self.distill_loss = DistillLoss(
            k=10, m_list=self.matryoshka_dim_list[1:]
        )
        self.cka_loss = LinearCKALoss(m_list=self.matryoshka_dim_list[1:])
        self.l2_reg_loss = nn.MSELoss()
        
        self.q_reps_trunc = {}
        self.p_reps_trunc = {}

    def forward(
        self,
        query: Dict[str, Tensor] = None,
        passage: Dict[str, Tensor] = None,
    ):
        """
        query: tuple(
            transformers.tokenization_utils_base.BatchEncoding, 
            List[List[int]]: (bs, (num_temporal_span, 2)) a list contains lists of temporal spans' start and end indices, such as [ [[4, 6]], [[21, 22], [10, 13], [76, 78]] ]
            List[List[tensor]]: (bs, (num_temporal_span, max_temporal_len)) a list contains lists of tensor that stores the token labels of the temporal spans for reconstruction, such as: 
            [
                [tensor([12518,  1516, 13206,     0,     0,], device='cuda:0')], 
                [
                    tensor([2251, 2249,    0,    0,    0,    0,], device='cuda:0'), 
                    tensor([2028, 1011, 2095, 3206,    0,    0], device='cuda:0'), 
                    tensor([2459, 2233, 2286,    0,    0,    0,], device='cuda:0')]
                ]
        )
        
        transformers.tokenization_utils_base.BatchEncoding's keys: 
            input_ids: (bs, seq_len), 
            attention_mask: (bs, seq_len)
        """
        if self.training:

            q, qt, qt_token_spans_list, qt_tokens_input_ids_list = query

            p, pt, pt_token_spans_list, pt_tokens_input_ids_list, _, _ = passage

            q_reps_base, p_reps_base = None, None

            num_neg = p["input_ids"].size(0) // q["input_ids"].size(0)

            q_reps, qt_reps = self.encode(q, qt_token_spans_list, num_neg, qt=qt, is_query=True)
            
            del q, qt_token_spans_list

            p_reps, pt_reps = self.encode(p, pt_token_spans_list, num_neg, qt=pt, is_query=False)
            
            del p, pt_token_spans_list

            loss, loss_partial = self.compute_loss(
                q_reps,
                qt_reps,
                p_reps,
                pt_reps,
                q_reps_base,
                p_reps_base,
                qt_tokens_input_ids_list,
                pt_tokens_input_ids_list,
            )
            losses = {"loss": loss}
            losses.update(loss_partial)
            

            return losses
        else:
            # Copy from EncoderModel's forward
            q_reps = self.encode(query, temporal_span_list=None, is_query=True) if query else None
            p_reps = self.encode(passage, temporal_span_list=None, is_query=False) if passage else None

            # for inference
            if q_reps is None or p_reps is None:
                return EncoderOutput(q_reps=q_reps, p_reps=p_reps)

            # for eval
            scores = self.compute_similarity(q_reps, p_reps)
            loss = None

            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=q_reps,
                p_reps=p_reps,
            )

    def compute_similarity(self, q_reps, p_reps):
        return torch.matmul(q_reps, p_reps.transpose(0, 1))
    
    def _calc_l2_reg_loss(self, q_reps_base, p_reps_base, q_reps_trunc, p_reps_trunc):
        pass

    def compute_loss(
        self,
        q_reps,
        qt_reps,
        p_reps,
        pt_reps,
        q_reps_base,
        p_reps_base,
        qt_tokens_input_ids_list,
        pt_tokens_input_ids_list, 
        pt_query_type_list=None, 
        p_allen_relation_list=None,
    ):
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}

        target = None
        row_idx = None
        no_filter_mask = None
        num_neg = p_reps.size(0) // q_reps.size(0)
        self.q_reps_trunc = {}
        self.p_reps_trunc = {}

        semantic_loss, semantic_partial_losses = self._calc_semantic_loss(
            q_reps, p_reps, target, num_neg,
        )
        total_loss += semantic_loss
        partial_losses.update(semantic_partial_losses)
        
        # Temporal contrastive loss
        if self.temporal:
            temporal_loss, temporal_partial_losses = self._calc_temporal_loss(
                q_reps, qt_reps, 
                p_reps, pt_reps, 
                qt_tokens_input_ids_list, pt_tokens_input_ids_list,
            )
            total_loss += temporal_loss
            partial_losses.update(temporal_partial_losses)

        if self.distillation:
            distillation_loss, distillation_partial_losses = self._calc_distillation_loss(q_reps, p_reps)
            total_loss += distillation_loss
            partial_losses.update(distillation_partial_losses)
        
        if self.l2_reg:
            pass
    
        if self.cka_reg:
            cka_reg_loss, cka_reg_partial_losses = self._calc_cka_reg_loss(q_reps, p_reps)
            total_loss += cka_reg_loss
            partial_losses.update(cka_reg_partial_losses)
        
        return total_loss, partial_losses

    def _calc_temporal_loss(self, q_reps, qt_reps, p_reps, pt_reps, qt_tokens_input_ids_list, pt_tokens_input_ids_list):
        
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        qt_reps_padded = torch.stack([
            F.pad(x, (0, 0, 0, self.max_temporal_length-x.size(0)), "constant", 0) for x in qt_reps
        ])
        qt_tokens_input_ids = torch.stack([
                x for xs in qt_tokens_input_ids_list for x in xs
            ])  # Flatten the list of lists; used for padding mask in temporal contrastive loss

        pt_reps_padded = torch.stack([
                F.pad(x, (0, 0, 0, self.max_temporal_length-x.size(0)), "constant", 0) for xs in pt_reps for x in xs if x != []
            ])
        pt_tokens_input_ids = torch.stack([x for xs in pt_tokens_input_ids_list for x in xs if x != []]) # Flatten the list of lists; used for padding mask in temporal contrastive loss

        # Passage inputs
        q_reps_new = [] # A list of query rep that correspond to a pair of (pos, neg(s)) passage for contrastive learning
        p_reps_new = []  # The list of corresponding pairs (pos, neg(s)) passag
        new_target = []  # the label for contrastive learning according to q_reps_new and p_reps_new

        qt_reps_mask = [] # the mask to filter out the corresponding qt_reps_projected for temporal contrastive learning with p_reps
        pt_reps_mask = [] # the mask to filter out pt_reps_projected for temporal contrastive learning with q_reps

        for q_rep, p_rep, pt_rep_list in zip(q_reps, p_reps.view(q_reps.size(0), -1, p_reps.size(-1)), pt_reps):
            """
                For all temporal in the passage side,
                if there exists a pair of positive and negative explicit/implicit temporal expreessions,
                we should perform Temporal contrastive learning for this sample.
                """
            if pt_rep_list != [] and pt_rep_list[0] != [] and any(z != [] for z in pt_rep_list[1:]):
                    # There must be 1 positive and at least 1 negative sample
                q_reps_new.append(q_rep)
                qt_reps_mask.append(True)
                new_target.append(len(p_reps_new))

                for i, j in zip(p_rep, pt_rep_list):
                    if isinstance(j, Tensor):
                        p_reps_new.append(i)
                        pt_reps_mask.append(True)
            else:
                # Positive sample has no temporal expression
                # or all negative samples have no temporal expression
                qt_reps_mask.append(False)
                for x in pt_rep_list:
                    if isinstance(x, Tensor):
                        pt_reps_mask.append(False)

        q_reps_new = torch.stack(q_reps_new)
        qt_reps_mask = torch.as_tensor(qt_reps_mask, dtype=torch.bool, device=q_reps.device)

        p_reps_new = torch.stack(p_reps_new)
        pt_reps_mask = torch.as_tensor(pt_reps_mask, dtype=torch.bool, device=q_reps.device)
            
        new_target = torch.as_tensor(new_target, dtype=torch.long, device=q_reps.device)

        if self.qt or self.qt_recon:
            qt_reps_projected, _ = self.temporal_projector(qt_reps_padded.detach() if self.detach_temporal else qt_reps_padded)


            # Take the average of (non-padded) temporal tokens
            if self.add_cls:
                # Important fix: add_cls prepends pooled anchor at pos 0; token-id masks misalign (prior --add_cls runs).
                mask = (qt_reps_padded.abs().sum(dim=-1) != 0).unsqueeze(-1)
            else:
                mask = (qt_tokens_input_ids != 0).unsqueeze(-1)
                
            qt_reps_projected = (qt_reps_projected * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        if self.pt or self.pt_recon:
            if self.pt != 0:
                pt_reps_projected, _ = self.temporal_projector(pt_reps_padded.detach() if self.detach_temporal else pt_reps_padded)
                

            # Take the average of (non-padded) temporal tokens
            if self.add_cls:
                # Important fix: add_cls prepends pooled anchor at pos 0; token-id masks misalign (prior --add_cls runs).
                mask = (pt_reps_padded.abs().sum(dim=-1) != 0).unsqueeze(-1)
            else:
                mask = (pt_tokens_input_ids != 0).unsqueeze(-1)

            pt_reps_projected = (pt_reps_projected * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        if self.qt != 0:
            score_qt_projected = self.compute_similarity(
                    norm(qt_reps_projected)[qt_reps_mask],
                    norm(p_reps_new[:, :self.temporal_dim]),
                )
            loss_qt_projected = self.cross_entropy(
                    score_qt_projected / self.temperature, new_target
                )
            loss_qt_projected = self.qt * loss_qt_projected
            total_loss += loss_qt_projected
            partial_losses[f"loss_qt_proj"] = loss_qt_projected.detach().clone()

        if self.pt != 0:
            score_pt_projected = self.compute_similarity(
                norm(q_reps_new[:, : self.temporal_dim]),
                norm(pt_reps_projected[pt_reps_mask]),
            )
            loss_pt_projected = self.cross_entropy(
                score_pt_projected / self.temperature,
                new_target,
            )
            loss_pt_projected = self.pt * loss_pt_projected
            total_loss += loss_pt_projected
            partial_losses[f"loss_pt_proj"] = loss_pt_projected.detach().clone()

        return total_loss, partial_losses

    def _calc_semantic_loss(self, q_reps, p_reps, target, num_neg):
        
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        for m in self.matryoshka_dim_list:
            q_reps_trunc = q_reps[:, :m]
            p_reps_trunc = p_reps[:, :m]

            if m != q_reps.size(-1):
                q_reps_trunc = norm(q_reps_trunc)
                p_reps_trunc = norm(p_reps_trunc)
            
            self.q_reps_trunc[m] = q_reps_trunc
            self.p_reps_trunc[m] = p_reps_trunc

            scores_semantic = self.compute_similarity(q_reps_trunc, p_reps_trunc).view(q_reps.size(0), -1)

            # Create useful masks for calculating different losses
            # Which will be reused later on
            if target is None:
                target, row_idx, no_filter_mask = self.get_index_and_masks(num_neg, scores_semantic)

            if self.filter_false_negatives:
                scores_semantic = self.mask_inbatch_negative_percentile(
                    scores_semantic, target, row_idx, no_filter_mask,   percentile=0.95
                )

            loss_semantic = self.cross_entropy(
                scores_semantic / self.temperature, target
            )
            total_loss += loss_semantic
            partial_losses[f"loss_{m}"] = loss_semantic.detach().clone()

        total_loss /= len(self.matryoshka_dim_list)
        
        return total_loss, partial_losses

    def _calc_distillation_loss(self, q_reps, p_reps):
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        loss_topk_q, loss_topk_partial_q = self.distill_loss(
            self.q_reps_trunc, self.matryoshka_dim, q=True,
        )
            
        loss_topk_p, loss_topk_partial_p = self.distill_loss(
            self.p_reps_trunc, self.matryoshka_dim, q=False,
        )

        total_loss += self.distillation * (loss_topk_q + loss_topk_p)
        partial_losses.update(loss_topk_partial_q)
        partial_losses.update(loss_topk_partial_p)
        
        return total_loss, partial_losses

    def _calc_cka_reg_loss(self, q_reps, p_reps):
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        loss_cka_q, loss_cka_partial_q = self.cka_loss(
            self.q_reps_trunc, 
            target_dim=self.matryoshka_dim,
            q=True,
        )
        
        loss_cka_p, loss_cka_partial_p = self.cka_loss(
            self.p_reps_trunc, 
            target_dim=self.matryoshka_dim,
            q=False,
        )

        total_loss += self.cka_reg * (loss_cka_q + loss_cka_p)
        partial_losses.update(loss_cka_partial_q)
        partial_losses.update(loss_cka_partial_p)
        
        return total_loss, partial_losses

    def encode(self, q, temporal_span_list=None, num_neg=1, qt=None, is_query=True):


        query_hidden_states = self.encoder(**q, return_dict=True)
        query_hidden_states = query_hidden_states.last_hidden_state
        pooled_hidden_states = self._pooling(query_hidden_states, q["attention_mask"])

        if self.training and temporal_span_list is not None:
            temporal_hidden_states = []
            temp = []

            for ix, (temporal_span_sublist, hidden_state) in enumerate(
                zip(temporal_span_list, query_hidden_states)
            ):
                if len(temporal_span_sublist) == 0:
                    if is_query:
                        temporal_hidden_states.append([])
                    else:
                        temp.append([])
                else:
                    if is_query:
                        start_token_index, end_token_index = temporal_span_sublist[0]
                        temporal_hidden_states.append(
                            hidden_state[start_token_index : end_token_index + 1]
                        )
                        if self.add_cls:
                            temporal_hidden_states[-1] = torch.cat((pooled_hidden_states[None, ix], temporal_hidden_states[-1]))
                    else:
                        start_token_index, end_token_index = temporal_span_sublist[0]
                        temp.append(
                            hidden_state[start_token_index : end_token_index + 1]
                        )
                        if self.add_cls:
                            temp[-1] = torch.cat((pooled_hidden_states[None, ix], temp[-1]))

                # Split according to the number of negatives
                if not is_query and ((ix + 1) % num_neg) == 0:
                    temporal_hidden_states.append(temp)
                    temp = []

            if not is_query and temp != []:
                temporal_hidden_states.append(temp)

            del query_hidden_states
            return pooled_hidden_states, temporal_hidden_states

        return pooled_hidden_states


class MRL(NaiveTemporal):
    def __init__(self, *args, **kwargs):
        super(MRL, self).__init__(*args, **kwargs)
        self._hidden_grad_buffers: Dict[str, Dict[str, Tensor]] = {}

    def _encode_last_hidden(self, inputs: Dict[str, Tensor], is_query: bool) -> Tensor:
        if self.encoder.name_or_path != "jinaai/jina-embeddings-v3":
            return self.encoder(**inputs, return_dict=True).last_hidden_state

        task = "retrieval.query" if is_query else "retrieval.passage"
        task_id = self.encoder._adaptation_map[task]
        adapter_mask = torch.full(
            (inputs["input_ids"].size(0),),
            task_id,
            dtype=torch.int32,
            device=inputs["input_ids"].device,
        )
        return self.encoder(
            **inputs, return_dict=True, adapter_mask=adapter_mask
        ).last_hidden_state

    def _build_temporal_token_mask(
        self,
        temporal_span_list: List[List[tuple]],
        seq_len: int,
        device: torch.device,
    ) -> Tensor:
        """Mark every token that falls inside any annotated temporal span."""
        mask = torch.zeros(
            len(temporal_span_list), seq_len, dtype=torch.bool, device=device
        )
        for ix, spans in enumerate(temporal_span_list):
            for start, end in spans:
                mask[ix, start : end + 1] = True
        return mask

    def _pool_masked_tokens(
        self, hidden: Tensor, token_mask: Tensor, attention_mask: Tensor
    ) -> Tensor:
        mask = token_mask & attention_mask.bool()
        masked_hiddens = hidden.masked_fill(~mask[..., None], 0.0)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
        return masked_hiddens.sum(dim=1) / denom

    def _register_hidden_grad_hooks(
        self,
        hidden: Tensor,
        temporal_mask: Tensor,
        attention_mask: Tensor,
        name: str,
    ) -> None:
        """Decompose hidden-state grads into length-invariant temporal vs non-temporal stats.

        A global L2 over all masked tokens scales roughly with sqrt(#tokens), so it
        confounds span length with per-token gradient strength. We instead average
        per-token gradient norms within each region.
        """
        valid = attention_mask.bool()

        def _hook(grad: Tensor) -> Tensor:
            token_norms = grad.norm(dim=-1)  # [B, L]

            temporal = temporal_mask & valid
            non_temporal = (~temporal_mask) & valid

            n_temp = temporal.sum(dim=1, keepdim=True).clamp(min=1)
            n_non = non_temporal.sum(dim=1, keepdim=True).clamp(min=1)

            per_token_temp = (
                (token_norms * temporal.float()).sum(dim=1, keepdim=True) / n_temp
            )
            per_token_non = (
                (token_norms * non_temporal.float()).sum(dim=1, keepdim=True) / n_non
            )
            relative_temp = per_token_temp / (
                per_token_temp + per_token_non
            ).clamp(min=1e-8)

            grad_temp_pooled = (grad * temporal.unsqueeze(-1)).sum(dim=1) / n_temp
            grad_non_pooled = (grad * non_temporal.unsqueeze(-1)).sum(dim=1) / n_non
            cosine_align = F.cosine_similarity(
                grad_temp_pooled, grad_non_pooled, dim=-1
            )

            self._hidden_grad_buffers[name] = {
                "per_token_temporal_norm": per_token_temp.detach(),
                "per_token_non_temporal_norm": per_token_non.detach(),
                "relative_temporal_magnitude": relative_temp.detach(),
                "pooled_cosine_alignment": cosine_align.detach(),
                "pooled_temporal": grad_temp_pooled.detach(),
                "pooled_non_temporal": grad_non_pooled.detach(),
                # Scalar debug only — not length-invariant across batches/spans.
                "raw_temporal_l2": grad_temp_pooled.norm().item(),
                "raw_non_temporal_l2": grad_non_pooled.norm().item(),
            }
            return grad

        hidden.register_hook(_hook)

    def _extract_temporal_span_hidden(
        self,
        hidden: Tensor,
        temporal_span_list: List[List[tuple]],
        pooled_hidden: Tensor,
        is_query: bool,
        num_neg: int = 1,
    ) -> List:
        """Mirror TemporalProjectorReconstruction.encode span slicing (token-level reps)."""
        temporal_hidden_states = []

        temp = []
        for ix, (spans, h) in enumerate(zip(temporal_span_list, hidden)):
            if not spans:
                if is_query:
                    temporal_hidden_states.append([])
                else:
                    temp.append([])
            else:
                start, end = spans[0]
                span_h = h[start : end + 1]
                if getattr(self, "add_cls", False):
                    span_h = torch.cat(
                        (pooled_hidden[ix : ix + 1], span_h), dim=0
                    )
                if is_query:
                    temporal_hidden_states.append(span_h)
                else:
                    temp.append(span_h)

            if not is_query and ((ix + 1) % num_neg) == 0:
                temporal_hidden_states.append(temp)
                temp = []

        if not is_query and temp:
            temporal_hidden_states.append(temp)

        return temporal_hidden_states

    def pop_temporal_grad_buffers(self) -> Dict[str, Dict[str, Tensor]]:
        """Read query/passage temporal vs non-temporal grads after ``loss.backward()``."""
        buffers = self._hidden_grad_buffers
        self._hidden_grad_buffers = {}
        return buffers

    def forward(
        self,
        query: Dict[str, Tensor] = None,
        passage: Dict[str, Tensor] = None,
    ):
        """
        query: tuple(
            transformers.tokenization_utils_base.BatchEncoding, 
            List[List[int]]: (bs, (num_temporal_span, 2)) a list contains lists of temporal spans' start and end indices, such as [ [[4, 6]], [[21, 22], [10, 13], [76, 78]] ]
            List[List[tensor]]: (bs, (num_temporal_span, max_temporal_len)) a list contains lists of tensor that stores the token labels of the temporal spans for reconstruction, such as: 
            [
                [tensor([12518,  1516, 13206,     0,     0,], device='cuda:0')], 
                [
                    tensor([2251, 2249,    0,    0,    0,    0,], device='cuda:0'), 
                    tensor([2028, 1011, 2095, 3206,    0,    0], device='cuda:0'), 
                    tensor([2459, 2233, 2286,    0,    0,    0,], device='cuda:0')]
                ]
        )
        
        transformers.tokenization_utils_base.BatchEncoding's keys: 
            input_ids: (bs, seq_len), 
            attention_mask: (bs, seq_len)
        """
        self.grad_buffers = {}

        if self.training_args.enhanced_temporal:
            q, qt, qt_token_spans_list, qt_tokens_input_ids_list = query
            p, pt, pt_token_spans_list, pt_tokens_input_ids_list, _, _ = passage
            num_neg = p["input_ids"].size(0) // q["input_ids"].size(0)

            q_hidden = self._encode_last_hidden(q, is_query=True)
            p_hidden = self._encode_last_hidden(p, is_query=False)

            q_reps = self._pooling(q_hidden, q["attention_mask"])
            p_reps = self._pooling(p_hidden, p["attention_mask"])

            if self.training:
                q_temporal_mask = self._build_temporal_token_mask(
                    qt_token_spans_list, q_hidden.size(1), q_hidden.device
                )
                p_temporal_mask = self._build_temporal_token_mask(
                    pt_token_spans_list, p_hidden.size(1), p_hidden.device
                )
                self._register_hidden_grad_hooks(
                    q_hidden, q_temporal_mask, q["attention_mask"], "query"
                )
                self._register_hidden_grad_hooks(
                    p_hidden, p_temporal_mask, p["attention_mask"], "passage"
                )
                q_reps.retain_grad()
                p_reps.retain_grad()

                # Span-level hidden states (same layout as TemporalProjectorReconstruction.encode).
                self._last_qt_hidden = self._extract_temporal_span_hidden(
                    q_hidden, qt_token_spans_list, q_reps, is_query=True
                )
                self._last_pt_hidden = self._extract_temporal_span_hidden(
                    p_hidden,
                    pt_token_spans_list,
                    p_reps,
                    is_query=False,
                    num_neg=num_neg,
                )
                # Masked pooled views of the same forward (for inspection / future losses).
                self._last_q_reps_temporal = self._pool_masked_tokens(
                    q_hidden, q_temporal_mask, q["attention_mask"]
                )
                self._last_q_reps_non_temporal = self._pool_masked_tokens(
                    q_hidden, ~q_temporal_mask, q["attention_mask"]
                )
                self._last_p_reps_temporal = self._pool_masked_tokens(
                    p_hidden, p_temporal_mask, p["attention_mask"]
                )
                self._last_p_reps_non_temporal = self._pool_masked_tokens(
                    p_hidden, ~p_temporal_mask, p["attention_mask"]
                )
        else:
            q, p = query, passage
            q_reps = self.encode_query(q) if q else None
            p_reps = self.encode_passage(p) if p else None

        if self.training:
            loss, loss_partial = self.compute_loss(
                q_reps,
                p_reps,
            )
            losses = {"loss": loss}
            losses.update(loss_partial)

            return losses
        else:
            # for inference
            if q_reps is None or p_reps is None:
                return EncoderOutput(q_reps=q_reps, p_reps=p_reps)

            # for eval
            scores = self.compute_similarity(q_reps, p_reps)
            loss = None

            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=q_reps,
                p_reps=p_reps,
            )

    def compute_similarity(self, q_reps, p_reps):
        return torch.matmul(q_reps, p_reps.transpose(0, 1))

    def compute_loss(
        self,
        q_reps,
        p_reps,
    ):
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}

        target = None
        num_neg = p_reps.size(0) // q_reps.size(0)
        self.q_reps_trunc = {}
        self.p_reps_trunc = {}

        semantic_loss, semantic_partial_losses = self._calc_semantic_loss(
            q_reps, p_reps, target, num_neg,
        )
        total_loss += semantic_loss
        partial_losses.update(semantic_partial_losses)

        return total_loss, partial_losses

    def _calc_semantic_loss(self, q_reps, p_reps, target, num_neg):
        
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        for m in self.matryoshka_dim_list:
            q_reps_trunc = q_reps[:, :m]
            p_reps_trunc = p_reps[:, :m]

            if m != q_reps.size(-1):
                q_reps_trunc = norm(q_reps_trunc)
                p_reps_trunc = norm(p_reps_trunc)
            
            self.q_reps_trunc[m] = q_reps_trunc
            self.p_reps_trunc[m] = p_reps_trunc

            scores_semantic = self.compute_similarity(q_reps_trunc, p_reps_trunc).view(q_reps.size(0), -1)

            # Create useful masks for calculating different losses
            # Which will be reused later on
            if target is None:
                target, row_idx, no_filter_mask = self.get_index_and_masks(num_neg, scores_semantic)

            if self.filter_false_negatives:
                scores_semantic = self.mask_inbatch_negative_percentile(
                    scores_semantic, target, row_idx, no_filter_mask,   percentile=0.95
                )

            loss_semantic = self.cross_entropy(
                scores_semantic / self.temperature, target
            )
            total_loss += loss_semantic
            partial_losses[f"loss_{m}"] = loss_semantic.detach().clone()

        total_loss /= len(self.matryoshka_dim_list)
        
        return total_loss, partial_losses


class Adaptor(nn.Module):
    def __init__(self, hidden_size):
        super(Adaptor, self).__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)

    def forward(self, inputs):
        return inputs + self.dense(inputs)


class MAdaptor(NaiveTemporal):
    def __init__(self, *args, **kwargs):
        super(MAdaptor, self).__init__(*args, **kwargs)
        self.adaptor = Adaptor(hidden_size=self.training_args.adaptor_dim)
        
        self.loss_pair_fn = PairwiseSimilarityLoss()
        self.loss_rec_fn = ReconstructionLoss()
        self.loss_topk_fn = TopKPairwiseSimilarityLoss(k=10)
        self.loss_rank_fn = RankLoss()
        
    def encode_query(self, qry, pooling=True):
        if self.encoder.name_or_path != "jinaai/jina-embeddings-v3":
            query_hidden_states = self.encoder(**qry, return_dict=True)
            query_hidden_states = query_hidden_states.last_hidden_state
            if pooling:
                return self._pooling(query_hidden_states, qry["attention_mask"]), self._pooling(self.adaptor(query_hidden_states), qry["attention_mask"])
            else:
                return query_hidden_states
        else:
            task = 'retrieval.query'
            task_id = self.encoder._adaptation_map[task]
            adapter_mask = torch.full((qry['input_ids'].size(0),), task_id, dtype=torch.int32, device=qry['input_ids'].device)
            query_hidden_states = self.encoder(
                **qry, return_dict=True, adapter_mask=adapter_mask,
            )
            query_hidden_states = query_hidden_states.last_hidden_state
            if pooling:            
                return self._pooling(query_hidden_states, qry["attention_mask"])
            else:
                return query_hidden_states

    def encode_passage(self, psg):
        # encode passage is the same as encode query
        if self.encoder.name_or_path != "jinaai/jina-embeddings-v3":
            return self.encode_query(psg)
        else:
            task = "retrieval.passage"
            task_id = self.encoder._adaptation_map[task]
            adapter_mask = torch.full((psg["input_ids"].size(0),),task_id,dtype=torch.int32,device=psg["input_ids"].device,)
            query_hidden_states = self.encoder(**psg, return_dict=True, adapter_mask=adapter_mask,)
            query_hidden_states = query_hidden_states.last_hidden_state
            return self._pooling(query_hidden_states, psg["attention_mask"])

    def _pooling(self, last_hidden_state, attention_mask):
        if self.pooling in ['cls', 'first']:
            reps = last_hidden_state[:, 0]
        elif self.pooling in ['mean', 'avg', 'average']:
            masked_hiddens = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
            reps = masked_hiddens.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        elif self.pooling in ['last', 'eos']:
            left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
            if left_padding:
                reps = last_hidden_state[:, -1]
            else:
                sequence_lengths = attention_mask.sum(dim=1) - 1
                batch_size = last_hidden_state.shape[0]
                reps = last_hidden_state[torch.arange(batch_size, device=last_hidden_state.device), sequence_lengths]
        else:
            raise ValueError(f'unknown pooling method: {self.pooling}')

        if not self.encoder.training and self.matryoshka_dim is not None:
            print(f"Eval with matryoshka dim {self.matryoshka_dim}")
            reps = reps[:, :self.matryoshka_dim]

        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps
        
    def compute_loss(self, q_reps, p_reps, adapted_q_reps, adapted_p_reps):
        
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}
        
        loss_pair_q, loss_pair_partial_q = self.loss_pair_fn(
            q_reps,
            adapted_q_reps,
            m_list=self.matryoshka_dim_list,
        )
        loss_rec_q = self.loss_rec_fn(q_reps, adapted_q_reps)
        loss_topk_q, loss_topk_partial_q = self.loss_topk_fn(
            q_reps, adapted_q_reps,
            m_list=self.matryoshka_dim_list,
        )
        total_loss_q = loss_pair_q + loss_rec_q + loss_topk_q
        
        loss_pair_p, loss_pair_partial_p = self.loss_pair_fn(
            p_reps,
            adapted_p_reps,
            m_list=self.matryoshka_dim_list,
        )
        loss_rec_p = self.loss_rec_fn(p_reps, adapted_p_reps)
        loss_topk_p, loss_topk_partial_p = self.loss_topk_fn(
            p_reps, adapted_p_reps,
            m_list=self.matryoshka_dim_list,
        )
        total_loss_p = loss_pair_p + loss_rec_p + loss_topk_p
        
        partial_losses.update({"loss_pair_q": loss_pair_q.detach().clone()})
        partial_losses.update({"loss_topk_q": loss_topk_q.detach().clone()})
        partial_losses.update({"loss_rec_q": loss_rec_q.detach().clone()})
        partial_losses.update(loss_pair_partial_q)
        partial_losses.update(loss_topk_partial_q)
        
        
        partial_losses.update({"loss_pair_p": loss_pair_p.detach().clone()})
        partial_losses.update({"loss_topk_p": loss_topk_p.detach().clone()})
        partial_losses.update({"loss_rec_p": loss_rec_p.detach().clone()})
        partial_losses.update(loss_pair_partial_p)
        partial_losses.update(loss_topk_partial_p)
        
        loss_rank, loss_rank_partial = self.loss_rank_fn(
            adapted_q_reps, adapted_p_reps,
            self.matryoshka_dim_list,
        )
        total_loss += total_loss_p + total_loss_q + loss_rank
        partial_losses.update({"loss_rank": loss_rank.detach().clone()})
        partial_losses.update(loss_rank_partial)
        
        loss_rank, loss_rank_partial = self.loss_rank_fn(
            adapted_q_reps, adapted_p_reps,
            self.matryoshka_dim_list,
        )
        total_loss += total_loss_p + total_loss_q + loss_rank
        partial_losses.update({"loss_rank": loss_rank.detach().clone()})
        partial_losses.update(loss_rank_partial)
        
        return total_loss, partial_losses
    
    def forward(
        self,
        query: Dict[str, Tensor] = None,
        passage: Dict[str, Tensor] = None,
    ):
        q, p = query, passage
            
        
        q_reps, adapted_q_reps = self.encode_query(q)
        p_reps, adapted_p_reps = self.encode_passage(p)
        
        
        if self.training:
            # Copy from EncoderModel's forward            
            loss, loss_partial = self.compute_loss(
                q_reps, p_reps, adapted_q_reps, adapted_p_reps,
            )
            
            losses = {"loss": loss}
            losses.update(loss_partial)
            
            return losses
        else:
            # for inference
            if adapted_q_reps is None or adapted_p_reps is None:
                return EncoderOutput(q_reps=adapted_q_reps, p_reps=adapted_p_reps)

            # for eval
            scores = self.compute_similarity(adapted_q_reps, adapted_p_reps)
            loss = None

            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=adapted_q_reps,
                p_reps=adapted_p_reps,
            )


class TempRetriever(NaiveTemporal):
    def __init__(self, *args, **kwargs):
        super(TempRetriever, self).__init__(*args, **kwargs)

    def forward(
        self,
        query: Dict[str, Tensor] = None,
        qt = None,
        passage: Dict[str, Tensor] = None,
        pt = None,
    ):
        if self.training:
            q, qt = query
            p, pt = passage

            q_reps, qt_reps = self.encode(q, qt)
            p_reps, pt_reps = self.encode(p, pt)

            loss, loss_partial = self.compute_loss(
                q_reps,
                qt_reps,
                p_reps,
                pt_reps,
            )
            losses = {"loss": loss}
            losses.update(loss_partial)

            return losses
        else:
            # Copy from EncoderModel's forward
            q_reps, qt_reps = None, None
            p_reps, pt_reps = None, None
            if query is not None:
                q_reps, qt_reps = self.encode(query, qt) 
            if passage is not None:
                p_reps, pt_reps = self.encode(passage, pt) 

            if query is None or passage is None:
                return TempRetrieverEncoderOutput(q_reps=q_reps, qt_reps=qt_reps, p_reps=p_reps, pt_reps=pt_reps)

            # for eval
            scores = self.compute_similarity(q_reps, p_reps)
            loss = None

            return EncoderOutput(
                loss=loss,
                scores=scores,
                q_reps=q_reps,
                p_reps=p_reps,
            )

    def encode(self, q, qt=None):
        query_hidden_states = self.encoder(**q, return_dict=True)
        query_hidden_states = query_hidden_states.last_hidden_state
        pooled_hidden_states = self._pooling(query_hidden_states, q["attention_mask"])

        qt_pooled_hidden_states = None
        if qt != None:
            qt_hidden_states = self.base_model(**qt, return_dict=True)
            qt_hidden_states = qt_hidden_states.last_hidden_state
            qt_pooled_hidden_states = self._pooling(qt_hidden_states, qt["attention_mask"])
        

        return pooled_hidden_states, qt_pooled_hidden_states

    def compute_loss(
        self,
        q_reps,
        qt_reps,
        p_reps,
        pt_reps,
    ):
        total_loss = torch.tensor(0.0, device=q_reps.device)
        partial_losses = {}

        q_reps = torch.mul(q_reps, qt_reps)
        p_reps = torch.mul(p_reps, pt_reps)

        scores = self.compute_similarity(q_reps, p_reps)
        scores = scores.view(q_reps.size(0), -1)

        target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
        target = target * (p_reps.size(0) // q_reps.size(0))

        loss = self.cross_entropy(scores / self.temperature, target)

        total_loss += loss
        partial_losses["loss"] = loss

        return total_loss, partial_losses

    @classmethod
    def load(cls,
             model_name_or_path: str,
             pooling: str = 'cls',
             normalize: bool = False,
             lora_name_or_path =  None,
             training_args = None,
             **hf_kwargs):
        """
        Slightly modify how to load the LoRA fine-tuned model to disable this warning: 
        UserWarning: Already found a `peft_config` attribute in the model. This will lead to having multiple adapters in the model. Make sure to know what you are doing!
        This is because the base_model will load a checkpoint that already has peft_config attribute in it.
        """
        with open(os.path.join(model_name_or_path, "full_config.json")) as f:
            default_config = json.load(f)
        
        semantic_model = cls.try_using_flash_attn(default_config['model_name_or_path'], hf_kwargs)
        
        temporal_model = cls.try_using_flash_attn(default_config['model_name_or_path'], hf_kwargs)
        
        from safetensors import safe_open
        tensors = {}
        with safe_open(f"{model_name_or_path}/model.safetensors", framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        
        model = cls(
            encoder=semantic_model,
            base_model=temporal_model,
            pooling=pooling,
            normalize=normalize,
            training_args=training_args,
        )
        model.load_state_dict(tensors)
        logger.info(f"Loaded model from {model_name_or_path}/model.safetensors")
        return model
