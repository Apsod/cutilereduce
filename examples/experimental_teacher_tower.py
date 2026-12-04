"""A static student–teacher tower with branch-local teacher gradient cuts."""

from cutilereduce.experimental import (
    Add,
    FoldOperator,
    FoldSpec,
    LogSumExp,
    LogWeightedSum,
    Product,
    TensorSpec,
    fold,
)
from cutilereduce.experimental.algebra.add import ScalarRecord
from cutilereduce.experimental.algebra.lws import LWSFactor
from cutilereduce.experimental.ir import axis_index, where


def make_teacher_tower(num_predictors: int = 3) -> FoldOperator:
    if num_predictors < 1:
        raise ValueError("a tower needs at least one predictor")
    algebra = Product(
        **{
            **{f"normalizer_{i}": LogSumExp() for i in range(num_predictors)},
            **{
                f"expectation_{i}": LogWeightedSum(())
                for i in range(num_predictors - 1)
            },
            "truth": Add(),
        }
    )
    spec = FoldSpec(
        inputs={
            **{
                f"logits_{i}": TensorSpec(("b", "r"), "float32")
                for i in range(num_predictors)
            },
            "target": TensorSpec(("b",), "int64"),
        },
        batch_axes=("b",),
        fold_axes=("r",),
        inner_axes=(),
    )

    def read_losses(semantic):
        losses = {
            f"loss_{i}": semantic[f"normalizer_{i}"].value
            - semantic[
                f"expectation_{i}" if i < num_predictors - 1 else "truth"
            ].value
            for i in range(num_predictors)
        }
        return {**losses, "total": sum(losses.values())}

    @fold(spec=spec, algebra=algebra, read=read_losses)
    def tower(inputs):
        logits = [inputs[f"logits_{i}"] for i in range(num_predictors)]
        components = {
            f"normalizer_{i}": ScalarRecord(value=value)
            for i, value in enumerate(logits)
        }
        components.update(
            {
                f"expectation_{i}": LWSFactor(
                    log_weight=logits[i + 1].detach(),
                    value=logits[i],
                )
                for i in range(num_predictors - 1)
            }
        )
        components["truth"] = ScalarRecord(
            value=where(axis_index("r") == inputs["target"], logits[-1], 0.0)
        )
        return algebra.value(**components)

    return tower


if __name__ == "__main__":
    print(make_teacher_tower().lower().map_fold.format())
