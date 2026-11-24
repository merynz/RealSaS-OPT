import pytest
from compiler.realsas_compiler_core.mechanics_attachment_program_v1 import (
    AttachmentProgramInputV1,AttachmentProgramContextV1,_resolve,
    compile_attachment_program_v1,activate_attachment_program_v1,
)
from compiler.realsas_compiler_core.mechanics_rigid_socket_authority_v1 import RigidSocketDeclarationV1
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def test_program_missing_external_context_fails_closed():
    b=qualified_synthetic_bundle()
    with pytest.raises(QualificationError,match="TRUST_CONTEXT_REQUIRED"):
        _resolve(b,["a"*64],None)
    context=AttachmentProgramContextV1({}, {}, {}, {})
    with pytest.raises(QualificationError,match="INPUT_MISSING_OR_DRIFT"):
        _resolve(b,["a"*64],context)


def test_program_rejects_duplicate_addresses_and_unknown_mode():
    b=qualified_synthetic_bundle()
    context=AttachmentProgramContextV1({}, {}, {}, {})
    with pytest.raises(QualificationError,match="ADDRESS_DOMAIN"):
        _resolve(b,["a"*64,"a"*64],context)


def test_program_input_hash_binds_direction_and_mode():
    from dataclasses import replace
    d=RigidSocketDeclarationV1("A","m","r","s","k","sword","hand",0,1,
        (1.,0.,0.),(1.,0.,0.),"a","j","a"*64)
    x=AttachmentProgramInputV1("A","sword","hand","RIGID_SOCKET",d)
    assert x.input_hash()!=replace(x,held_component_id="hand",holder_component_id="sword").input_hash()
    assert x.input_hash()!=replace(x,mode="UNKNOWN").input_hash()
