from __future__ import annotations

"""Immutable progression and real trainer-step runner for a 300–400 source pilot.

No import side effects, no downloading assets, no invented run/quality receipt.
Stage transitions are a TRAINING dependency graph, not a product inference
sequence. External stage-specific constructors must provide real pretrained
A/B task adapters and actual production source-backed trainer objects.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping
import json
import math
import os
import tempfile

from .product_real_pilot_cohort_v1 import (
    RealPilotAssetV1, RealPilotCohortReceiptV1,
    assert_train_only_source_v1, qualify_real_pilot_cohort_v1,
    SCHEMA as PRODUCTION_COHORT_SCHEMA, RESEARCH_SCHEMA as RESEARCH_COHORT_SCHEMA,
)

SCHEMA = "RealSaS.RSSvNext.Real400PilotPhaseLedger.v1"
RESEARCH_LEDGER_SCHEMA = "RealSaS.RSSvNext.Teacher101ResearchPhaseLedger.v1"

def _ledger_schema_for_cohort(cohort: RealPilotCohortReceiptV1) -> str:
    if cohort.schema == PRODUCTION_COHORT_SCHEMA:
        return SCHEMA
    if cohort.schema == RESEARCH_COHORT_SCHEMA:
        return RESEARCH_LEDGER_SCHEMA
    raise ValueError("RSS_VNEXT_PILOT_COHORT_SCHEMA_UNKNOWN")
STAGES = (
    "A_CANONICAL_SDXL",
    "B_PAIRED_RGB_NORMAL_MVADAPTER",
    "C_SLRM",
    "D_EMBEDDED_MIRA_CODEC",
    "E_MSTAR_GEOMETRY_BOOTSTRAP",
    "E_IRIS_GEOMETRY_SLR_GRAPHICS",
    "E_AXIS_MIRA_MSTAR_BINDING",
    "E_SOURCE_POSED_CONSEQUENCE",
    "E_FULL_SHARED_H_FINETUNE",
)
FINAL_TEST_STAGE = "UNSEEN_TEACHER_FREE_COMPILE"
STAGE_KIND = {
    "C_SLRM":"SLRM",
    "D_EMBEDDED_MIRA_CODEC":"MIRA_CODEC",
    **{x:"STRUCTURAL" for x in STAGES if x.startswith("E_")},
}
E_CURRICULUM = {
    name:name[2:] for name in STAGES if name.startswith("E_")
}


def _hex(v: object) -> bool:
    return type(v) is str and len(v)==64 and all(
        c in "0123456789abcdef" for c in v
    )


def _file_digest(path: str | Path) -> str:
    file=Path(path).expanduser()
    if not file.is_file() or file.is_symlink():
        raise ValueError("RSS_VNEXT_PILOT_REQUIRED_CHECKPOINT_FILE_MISSING")
    h=sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _digest_json(payload: object) -> str:
    return sha256(json.dumps(
        payload,sort_keys=True,separators=(",",":"),allow_nan=False,
    ).encode()).hexdigest()


@dataclass(frozen=True)
class PilotCompletedStageV1:
    stage: str
    cohort_sha256: str
    # The input source pretrained checkpoint and upstream TRAINED A/B
    # dependencies are independently recorded; do not collapse them.
    input_weights_sha256: str
    previous_stage_weights_sha256: str | None
    output_checkpoint_path: str
    output_checkpoint_sha256: str
    objective_policy_sha256: str
    optimizer_ownership_sha256: str
    validation_report_path: str
    validation_report_sha256: str
    gpu_evidence_path: str
    gpu_evidence_sha256: str
    audited_gradient_report_sha256: str
    trained_steps: int
    trained_examples: int
    val_examples: int
    gpu_device_name: str
    amp_dtype: str

    def validate(self) -> None:
        fields=(
            self.cohort_sha256,self.input_weights_sha256,
            self.output_checkpoint_sha256,self.objective_policy_sha256,
            self.optimizer_ownership_sha256,self.validation_report_sha256,
            self.gpu_evidence_sha256,self.audited_gradient_report_sha256,
        )
        if (
            self.stage not in STAGES
            or any(not _hex(x) for x in fields)
            or (self.previous_stage_weights_sha256 is not None
                and not _hex(self.previous_stage_weights_sha256))
            or type(self.trained_steps) is not int or self.trained_steps<1
            or type(self.trained_examples) is not int or self.trained_examples<1
            or type(self.val_examples) is not int or self.val_examples<1
            or type(self.gpu_device_name) is not str or not self.gpu_device_name
            or self.amp_dtype not in (("BF16","FP16","FP32") if self.stage.startswith("E_") else ("BF16","FP16"))
            or any(type(x) is not str or not x for x in (
                self.output_checkpoint_path,self.validation_report_path,
                self.gpu_evidence_path,
            ))
        ):
            raise ValueError("RSS_VNEXT_PILOT_STAGE_RECEIPT_INCOMPLETE")


@dataclass(frozen=True)
class PilotLedgerV1:
    schema: str
    cohort_sha256: str
    completed: tuple[PilotCompletedStageV1,...]

    @property
    def next_stage(self) -> str:
        return (STAGES[len(self.completed)]
                if len(self.completed)<len(STAGES) else FINAL_TEST_STAGE)

    @property
    def digest(self) -> str:
        return _digest_json(asdict(self))

    def validate(self) -> None:
        if (
            self.schema not in (SCHEMA, RESEARCH_LEDGER_SCHEMA) or not _hex(self.cohort_sha256)
            or type(self.completed) is not tuple
            or len(self.completed)>len(STAGES)
        ):
            raise ValueError("RSS_VNEXT_PILOT_STAGE_LEDGER_INVALID")
        prev=None
        for expected,receipt in zip(STAGES,self.completed):
            if type(receipt) is not PilotCompletedStageV1:
                raise TypeError("RSS_VNEXT_PILOT_STAGE_RECEIPT_TYPE")
            receipt.validate()
            if (
                receipt.stage!=expected
                or receipt.cohort_sha256!=self.cohort_sha256
                or receipt.previous_stage_weights_sha256!=prev
            ):
                raise ValueError("RSS_VNEXT_PILOT_STAGE_ORDER_OR_DEPENDENCY_DRIFT")
            prev=receipt.output_checkpoint_sha256

    def advance(
        self,receipt:PilotCompletedStageV1,*,
        cohort:RealPilotCohortReceiptV1,
    ) -> "PilotLedgerV1":
        self.validate()
        if (
            not cohort.source_evidence_bytes_verified
            or cohort.cohort_sha256!=self.cohort_sha256
            or self.schema != _ledger_schema_for_cohort(cohort)
        ):
            raise RuntimeError("RSS_VNEXT_PILOT_COHORT_SOURCE_BYTES_NOT_VERIFIED")
        receipt.validate()
        if receipt.stage!=self.next_stage:
            raise RuntimeError("RSS_VNEXT_PILOT_OUT_OF_ORDER_STAGE")
        previous=(
            self.completed[-1].output_checkpoint_sha256
            if self.completed else None
        )
        if receipt.previous_stage_weights_sha256!=previous:
            raise RuntimeError("RSS_VNEXT_PILOT_STAGE_PREVIOUS_WEIGHTS_DRIFT")
        # Distinguish *dependency* from model weight *handoff*.
        # B starts from its own genuine pretrained MV-Adapter, while taking
        # trained A outputs as conditioning. C starts from structural/vision
        # weights, while taking trained B outputs. Neither imports the prior
        # stage's UNet into its own optimizer. D and E do transport the full
        # shared student state and MUST match prior weights byte-for-byte.
        if (
            receipt.stage in ("D_EMBEDDED_MIRA_CODEC",)
            or receipt.stage.startswith("E_")
        ) and receipt.input_weights_sha256 != previous:
            raise RuntimeError("RSS_VNEXT_PILOT_STAGE_INPUT_CHECKPOINT_DRIFT")
        if (
            _file_digest(receipt.output_checkpoint_path)
                !=receipt.output_checkpoint_sha256
            or _file_digest(receipt.validation_report_path)
                !=receipt.validation_report_sha256
            or _file_digest(receipt.gpu_evidence_path)
                !=receipt.gpu_evidence_sha256
        ):
            raise RuntimeError("RSS_VNEXT_PILOT_STAGE_ARTIFACT_BYTES_DRIFT")
        validation=json.loads(Path(receipt.validation_report_path).read_text())
        gpu=json.loads(Path(receipt.gpu_evidence_path).read_text())
        if (
            type(validation) is not dict
            or validation.get("stage")!=receipt.stage
            or validation.get("cohort_sha256")!=self.cohort_sha256
            or validation.get("status")!="PASS"
            or validation.get("evaluation_split")!="VAL"
            or validation.get("val_examples")!=receipt.val_examples
            or validation.get("gradient_audit_sha256")
                !=receipt.audited_gradient_report_sha256
            or type(gpu) is not dict
            or gpu.get("device_type")!="cuda"
            or gpu.get("device_name")!=receipt.gpu_device_name
            or gpu.get("amp_dtype")!=receipt.amp_dtype
            or type(gpu.get("peak_allocated_mib")) not in (float,int)
            or not math.isfinite(gpu["peak_allocated_mib"])
            or gpu["peak_allocated_mib"]<=0
            or gpu.get("status")!="PASS"
        ):
            raise RuntimeError("RSS_VNEXT_PILOT_STAGE_REAL_GPU_OR_VALIDATION_MISSING")
        if (receipt.stage=="E_MSTAR_GEOMETRY_BOOTSTRAP"
            and cohort.teacher_family_coverage_train.get("SOURCE_COMPONENT_INVENTORY",0)>0):
            from .product_e_execution_evidence_v1 import requalify_e1_measured_validation_v1
            requalify_e1_measured_validation_v1(validation,receipt=receipt,cohort=cohort)
        elif (receipt.stage.startswith("E_")
              and cohort.teacher_family_coverage_train.get("SOURCE_COMPONENT_INVENTORY",0)>0):
            from .product_e_execution_evidence_v1 import requalify_later_e_measured_validation_v1
            requalify_later_e_measured_validation_v1(validation,receipt=receipt,cohort=cohort)
        new=PilotLedgerV1(
            schema=self.schema,cohort_sha256=self.cohort_sha256,
            completed=(*self.completed,receipt),
        )
        new.validate()
        return new


def empty_pilot_ledger_v1(cohort:RealPilotCohortReceiptV1)->PilotLedgerV1:
    if not cohort.source_evidence_bytes_verified:
        raise ValueError("RSS_VNEXT_PILOT_COHORT_BYTES_REQUIRED")
    result=PilotLedgerV1(_ledger_schema_for_cohort(cohort),cohort.cohort_sha256,())
    result.validate()
    return result


def save_pilot_ledger_v1(ledger:PilotLedgerV1,path:str|Path)->None:
    ledger.validate()
    destination=Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",encoding="utf-8",dir=destination.parent,
        prefix="rss-pilot-ledger-",suffix=".json",delete=False,
    ) as stream:
        temporary=Path(stream.name)
        json.dump(asdict(ledger),stream,sort_keys=True,indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary,destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_pilot_ledger_v1(path:str|Path)->PilotLedgerV1:
    raw=json.loads(Path(path).read_text())
    if (
        type(raw) is not dict or raw.get("schema") not in (SCHEMA, RESEARCH_LEDGER_SCHEMA)
        or type(raw.get("completed")) is not list
    ):
        raise ValueError("RSS_VNEXT_PILOT_LEDGER_STORAGE_INVALID")
    entries=tuple(PilotCompletedStageV1(**row) for row in raw["completed"])
    ledger=PilotLedgerV1(raw["schema"],raw["cohort_sha256"],entries)
    ledger.validate()
    return ledger


def requalify_pilot_ledger_artifacts_v1(
    ledger:PilotLedgerV1, *, cohort:RealPilotCohortReceiptV1,
)->None:
    """Recheck every PREVIOUS stage at each new phase launch.

    Structural validation alone accepts a loaded JSON ledger containing
    SHA-shaped claims. The original advance() court additionally checks
    actual output checkpoint bytes, VAL report bytes and its gradient
    statement, and actual CUDA evidence bytes/schema. Replay it from
    the user's identical source-verified cohort: no missing/altered prior
    artifact may authorize an A/B/C/D/E optimizer.
    """
    ledger.validate()
    if (
        not cohort.source_evidence_bytes_verified
        or ledger.cohort_sha256!=cohort.cohort_sha256
    ):
        raise RuntimeError("RSS_VNEXT_PILOT_REQUALIFY_COHORT_DRIFT")
    reconstructed=empty_pilot_ledger_v1(cohort)
    for receipt in ledger.completed:
        reconstructed=reconstructed.advance(receipt,cohort=cohort)
    if reconstructed.digest!=ledger.digest:
        raise RuntimeError("RSS_VNEXT_PILOT_REQUALIFY_REPLAY_DRIFT")


@dataclass(frozen=True)
class RealPilotTrainingEnvelopeV1:
    """Caller must supply an independently source-admitted trainer batch."""
    source_id: str
    source_asset_sha256: str
    batch: Any


def run_source_qualified_pilot_updates_v1(
    *, trainer:Any, staged_examples:Iterable[RealPilotTrainingEnvelopeV1],
    source_index:Mapping[str,RealPilotAssetV1],
    cohort:RealPilotCohortReceiptV1,
    max_steps:int,
    on_completed_window=None,
    retain_reports:bool=True,
) -> list[dict[str,object]]:
    """Execute actual trainer train_step; never train VAL or UNSEEN_TEST.

    Adapters must perform their *own* source-tensor/teacher receipt validation;
    this outer court prevents source and identity leakage in the pilot loader.
    True A/B stage adapters are still required; importing a pretrained
    pipeline alone does not implement a task trainer.
    """
    if (
        not cohort.source_evidence_bytes_verified
        or type(max_steps) is not int or max_steps<1
        or max_steps>1_000_000
        or not callable(getattr(trainer,"train_step",None))
    ):
        raise ValueError("RSS_VNEXT_PILOT_TRAINER_NOT_ADMITTED")
    manifest=getattr(trainer,"dataset_manifest_sha256",
             getattr(trainer,"manifest_sha256",None))
    if manifest is None or manifest!=cohort.cohort_sha256:
        raise ValueError("RSS_VNEXT_PILOT_TRAINER_MANIFEST_IDENTITY_DRIFT")
    # A subset or caller-invented TRAIN record is not proof of membership in
    # the user's exact sealed cohort. Reconstruct its immutable
    # identity from ALL split entries before allowing a single optimizer step.
    if (
        not isinstance(source_index, Mapping) or not source_index
        or any(
            type(item) is not RealPilotAssetV1 or key != item.source_id
            for key, item in source_index.items()
        )
    ):
        raise ValueError("RSS_VNEXT_PILOT_TRAIN_SOURCE_INDEX_MISSING")
    indexed_cohort=qualify_real_pilot_cohort_v1(tuple(source_index.values()), schema=cohort.schema)
    if indexed_cohort.cohort_sha256 != cohort.cohort_sha256:
        raise ValueError("RSS_VNEXT_PILOT_TRAIN_SOURCE_INDEX_COHORT_DRIFT")
    current_step=getattr(trainer,"global_step",getattr(trainer,"step",None))
    if type(current_step) is not int or current_step<0:
        raise ValueError("RSS_VNEXT_PILOT_TRAINER_PROGRESS_COUNTER_REQUIRED")
    k=getattr(trainer,"gradient_accumulation_steps",1)
    if type(k) is not int or not 1<=k<=32:
        raise ValueError("RSS_VNEXT_PILOT_ACCUMULATION_POLICY")
    if k>1 and not callable(getattr(trainer,"train_accumulated_step_v1",None)):
        raise ValueError("RSS_VNEXT_PILOT_ACCUMULATION_TRAINER_REQUIRED")
    def verify(envelope):
        if type(envelope) is not RealPilotTrainingEnvelopeV1:
            raise TypeError("RSS_VNEXT_PILOT_BATCH_ENVELOPE_INVALID")
        item=source_index.get(envelope.source_id)
        if (
            item is None or item.source_asset_sha256
                !=envelope.source_asset_sha256
        ):
            raise ValueError("RSS_VNEXT_PILOT_BATCH_ASSET_BINDING_DRIFT")
        assert_train_only_source_v1(item,cohort)
        # An admitted TRAIN envelope can otherwise wrap an unrelated
        # source-qualified validation batch. Every actual trainer must resolve
        # its immutable batch receipt key into THIS source asset SHA.
        verifier=getattr(trainer,"assert_pilot_batch_source_asset_v1",None)
        if not callable(verifier):
            raise RuntimeError("RSS_VNEXT_PILOT_BATCH_SOURCE_IDENTITY_VERIFIER_REQUIRED")
        verifier(envelope.batch,item.source_asset_sha256)
        return item

    def report_row(result,envelope,item,step):
        scalar=(
            result.get("total_loss",result.get("loss",result.get("total")))
            if isinstance(result,dict) else
            getattr(result,"total_loss",getattr(result,"loss",None))
        )
        try:
            value=float(scalar.detach().item())
        except (TypeError,AttributeError,ValueError,RuntimeError) as exc:
            raise RuntimeError("RSS_VNEXT_PILOT_TRAIN_LOSS_TENSOR_REQUIRED") from exc
        if not math.isfinite(value):
            raise RuntimeError("RSS_VNEXT_PILOT_TRAIN_NONFINITE_LOSS")
        report={"source_id":envelope.source_id,"step":step,"total_loss":value}
        recovery=getattr(result,"component_recovery_reason","")
        if getattr(trainer,"research_native_premesh",False):
            status=result.native_first_realization_status
            report.update(research_only=True,extraction_attempted=status!="NOT_ATTEMPTED",
                          native_first_realization_status=status,
                          product_stage_completion_allowed=False,
                          native_first_task_gradient_norms=dict(result.native_first_task_gradient_norms or {}))
        if recovery:
            report["component_recovery_reason"]=recovery
            report["indexed_mstar_loss_available"]=False
        if getattr(getattr(trainer,"model",None),"cfg",None) is not None and (
            getattr(trainer.model.cfg,"component_signed_field_enabled",False)
            and getattr(trainer,"training_profile",None)=="PRODUCT_SEEDED_IRIS_TESSA_V1"
        ):
            from .product_e_execution_evidence_v1 import measured_e_objectives_v1
            report.update(source_asset_sha256=item.source_asset_sha256,
                objectives=measured_e_objectives_v1(result),
                component_recovery_reason=recovery,
                indexed_mstar_loss_available=getattr(result,"seeded_tessa_loss",None) is not None,
                gradient_norm=float(result.gradient_norm.detach().item()),
                gradient_owners=list(result.measured_gradient_owners))
            if not math.isfinite(report["gradient_norm"]):
                raise RuntimeError("RSS_VNEXT_E_MEASURED_GRADIENT_NONFINITE")
        return report

    if (on_completed_window is not None and not callable(on_completed_window)) or type(retain_reports) is not bool:
        raise ValueError("RSS_VNEXT_PILOT_WINDOW_OBSERVER")
    reports=[]
    iterator=iter(staged_examples)
    for _ in range(max_steps):
        previous_step=getattr(trainer,"global_step",getattr(trainer,"step",None))
        if previous_step!=current_step:
            raise RuntimeError("RSS_VNEXT_PILOT_TRAINER_EXTERNAL_STEP_DRIFT")
        if k==1:
            try:
                envelope=next(iterator)
            except StopIteration as exc:
                raise RuntimeError("RSS_VNEXT_PILOT_TRAIN_STREAM_EARLY_END") from exc
            item=verify(envelope)
            result=trainer.train_step(envelope.batch)
            window=[report_row(result,envelope,item,previous_step+1)]
        else:
            identities=[]
            def batches():
                for _micro in range(k):
                    try:
                        env=next(iterator)
                    except StopIteration:
                        return
                    asset=verify(env)
                    identities.append((env.source_id,asset))
                    yield env.batch
            def observe(result,index):
                source_id,asset=identities[index-1]
                row=report_row(result,RealPilotTrainingEnvelopeV1(source_id,asset.source_asset_sha256,None),
                               asset,previous_step+1)
                row["microbatch_index"]=index
                row["accumulation_steps"]=k
                return row
            window,norm=trainer.train_accumulated_step_v1(batches(),observe=observe)
            if len(window)!=k or not math.isfinite(norm):
                raise RuntimeError("RSS_VNEXT_PILOT_ACCUMULATION_RESULT_DRIFT")
            for row in window:
                row["optimizer_gradient_norm"]=norm
        current_step=getattr(trainer,"global_step",getattr(trainer,"step",None))
        if type(current_step) is not int or current_step!=previous_step+1:
            raise RuntimeError("RSS_VNEXT_PILOT_TRAINER_OPTIMIZER_STEP_NOT_RECORDED")
        if on_completed_window is not None:
            on_completed_window(window)
        if retain_reports:
            reports.extend(window)
    return reports


__all__=[
    "SCHEMA","STAGES","STAGE_KIND","E_CURRICULUM","FINAL_TEST_STAGE",
    "PilotCompletedStageV1","PilotLedgerV1","empty_pilot_ledger_v1",
    "save_pilot_ledger_v1","load_pilot_ledger_v1",
    "requalify_pilot_ledger_artifacts_v1",
    "RealPilotTrainingEnvelopeV1","run_source_qualified_pilot_updates_v1",
]
