"""The API's handling of a lossy IR (R4.6, FR-5.4).

`studio_ir` gained an opaque `Custom` node so a model with one
hand-written block keeps a real diagram for its other layers. Two things
in `studio_ir` now *refuse* rather than approximate — codegen, which has
no body to render, and the cost estimate, whose totals would silently
omit the opaque block — and both refusals reach the API through call
sites that previously could not fail. Unhandled they would surface as
500s on a perfectly ordinary request, which is what these tests pin.

Pure: both are translation logic, so neither needs Postgres.
"""

import pytest
from studio_ir import LayerNode, ModelIR, build_shape_report

from studio_api.errors import ApiError
from studio_api.mlmodels.service import _render_for, get_cost_estimate
from studio_api.models import ModelVersion


def custom_ir() -> ModelIR:
    return ModelIR(
        name="Partly",
        input_shape=[8],
        nodes=[
            LayerNode(id="fc1", type="Linear", params={"in_features": 8, "out_features": 4}),
            LayerNode(
                id="block", type="Custom", params={"class_name": "MyBlock"}, inputs=["fc1"]
            ),
            LayerNode(id="act", type="ReLU", inputs=["block"]),
        ],
        output="act",
    )


def plain_ir() -> ModelIR:
    return ModelIR(
        name="Plain",
        input_shape=[4],
        nodes=[
            LayerNode(id="fc", type="Linear", params={"in_features": 4, "out_features": 2})
        ],
        output="fc",
    )


class TestCodegenRefusalReachesTheClientAsA422:
    def test_rendering_a_lossy_ir_is_a_validation_error_not_a_crash(self) -> None:
        with pytest.raises(ApiError) as caught:
            _render_for(custom_ir())
        assert caught.value.status == 422

    def test_the_reason_survives_the_translation(self) -> None:
        # The user needs to know *why* the builder cannot save this, not
        # just that something went wrong.
        with pytest.raises(ApiError) as caught:
            _render_for(custom_ir())
        assert "custom module" in caught.value.message

    def test_a_fully_supported_ir_still_renders(self) -> None:
        code = _render_for(plain_ir())
        assert "class Plain(nn.Module):" in code
        assert "nn.Linear(in_features=4, out_features=2)" in code


class TestCostRefusalReachesTheClientAsA422:
    def test_costing_a_lossy_version_is_a_validation_error(self) -> None:
        version = ModelVersion(
            ir=custom_ir().model_dump(),
            shape_report=build_shape_report(custom_ir()).model_dump(),
        )
        with pytest.raises(ApiError) as caught:
            get_cost_estimate(version, batch=32, optimizer="adam")
        assert caught.value.status == 422
        assert "cannot be estimated" in caught.value.message

    def test_a_version_with_no_ir_at_all_keeps_its_own_message(self) -> None:
        # The pre-existing 422 for opaque code must not be swallowed by the
        # new one: they are different situations with different remedies.
        version = ModelVersion(ir=None, shape_report=None)
        with pytest.raises(ApiError) as caught:
            get_cost_estimate(version, batch=32, optimizer="adam")
        assert caught.value.status == 422
        assert "no IR" in caught.value.message

    def test_a_fully_supported_version_still_costs(self) -> None:
        version = ModelVersion(
            ir=plain_ir().model_dump(),
            shape_report=build_shape_report(plain_ir()).model_dump(),
        )
        report = get_cost_estimate(version, batch=32, optimizer="adam")
        assert report.flops_per_sample == 2 * (4 * 2) + 2


class TestStoredReportsStayReadable:
    def test_a_report_saved_before_the_complete_flag_existed_still_loads(self) -> None:
        """`complete` defaults to True rather than being required, because
        every shape report already in the database was necessarily built
        from a fully-known IR — the opaque node did not exist yet. A
        required field would have made those rows unparseable."""
        from studio_ir.shapes import ShapeReport

        legacy = build_shape_report(plain_ir()).model_dump()
        del legacy["complete"]
        assert ShapeReport.model_validate(legacy).complete is True
