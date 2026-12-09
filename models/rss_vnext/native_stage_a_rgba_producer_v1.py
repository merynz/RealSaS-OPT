"""Worker-owned Stage A producer for the existing single-reference runtime."""
from dataclasses import dataclass
import math
import torch
from .realsas_single_reference_stage_a_v1 import (
    NativeSingleReferenceCanonicalizerV1,NATIVE_ALPHA_POLICY,scheduler_identity_v1,_sha,
)
from .factory_reference_layer_bank_v1 import digest_json


@dataclass(frozen=True)
class NativeStageARGBAProducerV1:
    model: NativeSingleReferenceCanonicalizerV1
    scheduler: object
    task_sha256: str
    scheduler_sha256: str
    seed: int
    height: int=1024
    width: int=640
    steps: int=40
    guidance: float=5.

    def validate(self):
        m=self.model
        from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,SQUARE_INPUT_POLICY,require_reference_framing_v8
        framing=require_reference_framing_v8(getattr(m,"_verified_stage_a_canonical_input_policy",LEGACY_INPUT_POLICY))
        if framing==SQUARE_INPUT_POLICY and (self.height,self.width)!=(1024,1024):
            raise ValueError("NATIVE_STAGE_A_SQUARE_RUNTIME_FRAMING_HOLD")
        if (type(m) is not NativeSingleReferenceCanonicalizerV1 or m.training
                or m.alpha_head is None or m.alpha_head.training
                or not _sha(self.task_sha256) or not _sha(self.scheduler_sha256)
                or getattr(m,"_verified_native_stage_a_task_sha256",None)!=self.task_sha256
                or getattr(m,"_verified_native_alpha_policy",None)!=NATIVE_ALPHA_POLICY
                or getattr(m,"_verified_native_sampling_scheduler_sha256",None)!=self.scheduler_sha256
                or scheduler_identity_v1(self.scheduler)!=self.scheduler_sha256
                or type(self.seed) is not int or not 0<=self.seed<2**63
                or any(type(v) is not int or not 64<=v<=2048 or v%8 for v in (self.height,self.width))
                or type(self.steps) is not int or not 1<=self.steps<=256
                or type(self.guidance) not in (float,int) or not math.isfinite(self.guidance)
                or not 1<self.guidance<=30):
            raise ValueError("NATIVE_STAGE_A_RGBA_RUNTIME_TRUST_REQUIRED")

    @property
    def reference_pose_policy(self):
        from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,require_reference_policy_v8
        return require_reference_policy_v8(getattr(self.model,"_verified_reference_pose_policy",LEGACY_REFERENCE_POLICY))

    @property
    def policy_sha256(self):
        self.validate()
        from .reference_pose_policy_v8 import reference_pose_policy_fields_v8
        from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,reference_framing_fields_v8
        return digest_json(dict(schema="BUSTED.NativeStageARGBAProducer.v1",
            **reference_framing_fields_v8(getattr(self.model,"_verified_stage_a_canonical_input_policy",LEGACY_INPUT_POLICY)),
            **reference_pose_policy_fields_v8(self.reference_pose_policy),
            task_sha256=self.task_sha256,scheduler_sha256=self.scheduler_sha256,
            alpha_policy=NATIVE_ALPHA_POLICY,seed=self.seed,height=self.height,width=self.width,
            steps=self.steps,guidance=self.guidance))

    @torch.no_grad()
    def __call__(self,original_rgba):
        self.validate()
        scheduler=type(self.scheduler).from_config(self.scheduler.config)
        if scheduler_identity_v1(scheduler)!=self.scheduler_sha256:
            raise ValueError("NATIVE_STAGE_A_RGBA_SCHEDULER_CLONE_DRIFT")
        device=next(self.model.parameters()).device
        rgba=self.model.sample_rgba(original_rgba.to(device),scheduler=scheduler,
            generator=torch.Generator(device=device).manual_seed(self.seed),
            height=self.height,width=self.width,steps=self.steps,guidance=self.guidance)
        return rgba.to(original_rgba.device,dtype=torch.float32)
