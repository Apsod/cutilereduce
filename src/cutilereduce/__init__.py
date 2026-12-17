"""Public operator/algebra authoring and backend-neutral compilation API.

Inspection and scheduling overrides live in their owning subpackages.
"""

from cutilereduce.algebra import (
    Add,
    AddMonoid,
    Affine,
    AffineLWS,
    AffineLWSExecutionMonoid,
    AffineLWSMonoid,
    AffineMonoid,
    AlgebraStructure,
    AlgebraValue,
    CompositeStructure,
    CompositeValue,
    FinalizeContext,
    FoldAlgebra,
    LogPolarComplexProduct,
    LogPolarExecutionMonoid,
    LogPolarExecutionState,
    LogPolarMonoid,
    LogPolarValue,
    LogScaleAffine,
    LogSumExp,
    LogWeightedSum,
    Monoid,
    PartialSemigroup,
    Product,
    ProductAlgebra,
    ProductMonoid,
    ProductSemigroup,
    ScanResult,
    SemidirectProduct,
    SemidirectProductAlgebra,
    SemidirectProductMonoid,
    StructuredValue,
    TensorField,
    TensorStructure,
    record,
)
from cutilereduce.ir.core import (
    ContractionPrecision,
    TensorBuilder,
    TensorSignature,
    TensorValue,
    current_builder,
    trace_scope,
)
from cutilereduce.ir.precision import PrecisionPolicy
from cutilereduce.compiler.fold import (
    FoldFactor,
    FoldSpec,
    MapFunction,
    OutputFunction,
    TensorSpec,
)
from cutilereduce.compiler.operator import (
    FoldMaps,
    FoldOperator,
    fold,
)
from cutilereduce.compiler.scan import (
    ScanMaps,
    ScanOperator,
    ScanProgram,
    ScanSpec,
    scan,
)
from cutilereduce.compiler.scan_fold import (
    ScanFoldMaps,
    ScanFoldOperator,
    ScanFoldProgram,
    ScanFoldSpec,
    scan_fold,
)
from .api import analyze, compile, jit_fold, tune
from .testing import verify_algebra
from .backends.cpu.backend import CpuBackend
from .backends.cpu.schedule import CpuTarget
from .backends.cutile.backend import CuTileBackend
from .backends.cutile.target import CuTileTarget

__all__ = ['Add', 'AddMonoid', 'Affine', 'AffineLWS', 'AffineLWSExecutionMonoid', 'AffineLWSMonoid', 'AffineMonoid', 'AlgebraStructure', 'AlgebraValue', 'CompositeStructure', 'CompositeValue', 'ContractionPrecision', 'CpuBackend', 'CpuTarget', 'CuTileBackend', 'CuTileTarget', 'FinalizeContext', 'FoldAlgebra', 'FoldFactor', 'FoldMaps', 'FoldOperator', 'FoldSpec', 'LogPolarComplexProduct', 'LogPolarExecutionMonoid', 'LogPolarExecutionState', 'LogPolarMonoid', 'LogPolarValue', 'LogScaleAffine', 'LogSumExp', 'LogWeightedSum', 'MapFunction', 'Monoid', 'OutputFunction', 'PartialSemigroup', 'PrecisionPolicy', 'Product', 'ProductAlgebra', 'ProductMonoid', 'ProductSemigroup', 'ScanFoldMaps', 'ScanFoldOperator', 'ScanFoldProgram', 'ScanFoldSpec', 'ScanMaps', 'ScanOperator', 'ScanProgram', 'ScanResult', 'ScanSpec', 'SemidirectProduct', 'SemidirectProductAlgebra', 'SemidirectProductMonoid', 'StructuredValue', 'TensorBuilder', 'TensorField', 'TensorSignature', 'TensorSpec', 'TensorStructure', 'TensorValue', 'analyze', 'compile', 'current_builder', 'fold', 'jit_fold', 'record', 'scan', 'scan_fold', 'trace_scope', 'tune', 'verify_algebra']
