from __future__ import annotations

import importlib.util
import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Union, Optional, NamedTuple, cast

import numpy as np
from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from phenotypic.schema import OBJECT

if TYPE_CHECKING:
    from phenotypic._core._grid_image import GridImage
    from phenotypic._core._image import Image
    from phenotypic._core._image_pipeline import ImagePipeline
    from phenotypic.sdk_._embedding_tables import EmbeddingPayload

import pandas as pd
from typing import Dict, List, Tuple
import inspect
import time
import sys

from phenotypic.abc_ import (
    BaseOperation,
    ImageOperation,
    MeasureEmbedding,
    MeasureFeatures,
)
from phenotypic.abc_._measure_embedding import is_out_of_memory
from phenotypic.abc_._post_measurement import PostMeasurement
from phenotypic._core._pipeline_parts._step_order_check import step_order_checked
from phenotypic.analysis.abc_._model_fitter import ModelFitter
from phenotypic.analysis.abc_._set_analyzer import SetAnalyzer
# Import the entry type from the qc._recipe *submodule* (not the package
# __init__) so the edge stays ``_core -> qc._recipe -> analysis.abc_`` and
# never pulls in qc._runner / _cli / gui at module load.
from phenotypic.sdk_._qc_recipe import QcRecipeEntry
from phenotypic.sdk_.mixin import LazyWidgetMixin
from phenotypic.plotting._pipeline import PlotBinding, normalize_plot_bindings

logger = logging.getLogger("ImagePipeline")

#: The remedy for a measure() merge conflict that is not about the grid.
_GENERIC_CONFLICT_ADVICE = (
    "Each column must come from one measurement, or from several that agree "
    "on every colony: remove one of the steps, or configure them so their "
    "output columns differ."
)


def _normalize_operation_collection(
        value: Any,
        kind: str,
        expected_type: type | tuple[type, ...] | None = None,
) -> Any:
    """Normalize a ``list | dict`` of operations into a name-keyed dict.

    Shared list-to-dict normalization used by both the ``set_*`` mutators
    and the ``field_validator``s on :class:`ImagePipelineCore` so the two
    code paths always agree. A list is keyed by class name (deduplicated
    with numeric suffixes). A dict is passed through unchanged. ``None``
    yields an empty dict. Any other type raises :class:`TypeError`.

    Args:
        value: The raw ``list``/``dict``/``None`` collection to normalize.
        kind: Human-readable collection name used in the ``TypeError``
            message (e.g. ``"ops"``, ``"meas"``).
        expected_type: Optional class (or tuple of classes); when given,
            list entries are filtered to instances of this type before
            keys are derived — matching the historical ``set_meas`` /
            ``set_post`` / ``set_filters`` behaviour.

    Returns:
        The normalized name-keyed ``dict`` (or the input unchanged when it
        is already a dict / not a recognised collection — pydantic then
        reports the type error).

    Raises:
        TypeError: If ``value`` is neither a list, a dict, nor ``None``.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        if expected_type is not None:
            items = [x for x in value if isinstance(x, expected_type)]
            if len(items) != len(value):
                raise TypeError(
                        f"every {kind} list entry must be an instance of "
                        f"{expected_type}; got "
                        f"{[type(x).__name__ for x in value]}"
                )
        else:
            items = list(value)
        names = ImagePipelineCore._make_unique(
                [x.__class__.__name__ for x in items]
        )
        return {names[i]: items[i] for i in range(len(items))}
    raise TypeError(
            f"{kind} must be a list or a dictionary, got {type(value)}"
    )


def _layers_modified_by(operation: BaseOperation) -> tuple[str, ...] | None:
    """Return layer names modified by this operation, or None for read-only ops.

    Args:
        operation: An operation instance from the pipeline.

    Returns:
        Tuple of layer name strings that this operation modifies,
        or ``None`` if the operation is read-only (e.g. measurements).
    """
    from phenotypic.abc_ import (
        ImageCorrector,
        ImageEnhancer,
        MeasureFeatures,
        ObjectDetector,
        ObjectRefiner,
    )

    if isinstance(operation, MeasureFeatures):
        return None
    if isinstance(operation, ImageCorrector):
        return ("rgb", "gray", "detect_mat", "objmap")
    if isinstance(operation, ImageEnhancer):
        return ("detect_mat",)
    if isinstance(operation, (ObjectDetector, ObjectRefiner)):
        return ("objmap",)
    return ("rgb", "gray", "detect_mat", "objmap")


class IntermediateResult(NamedTuple):
    """Result of ``apply_with_intermediates``.

    Attributes:
        image: The final processed image (same type as the input).
        intermediates: Dictionary mapping operation names to image snapshots
            taken after each operation. Values are ``Image`` copies when
            results are kept in memory, or ``None`` when saved to disk.
    """

    image: Union[GridImage, Image]
    intermediates: Dict[str, Optional[Image]]


class ImagePipelineCore(BaseOperation, LazyWidgetMixin):
    """
    Represents a handler for processing and measurement queues used in Image operations
    and feature extraction tasks.

    This class manages two queues: a processing queue and a measurement queue. The processing
    queue contains Image operations that are applied sequentially to an Image. The measurement
    queue contains feature extractors that are used to analyze an Image and produce results
    as a pandas DataFrame. Both queues are optional and can be specified as dictionaries. If not
    provided, empty queues are initialized by default to enable flexibility in pipeline
    construction and usage.

    Attributes:
        name (str): A unique identifier for this pipeline. Defaults to a randomly
            generated UUID4 string if not provided during initialization.
        desc (str): Pipeline description accessed via property. Returns the class docstring
            if no custom description was set. Can be modified via the property setter.
        _ops (Dict[str, ImageOperation]): A dictionary where keys are string
            identifiers and values are `ImageOperation` objects representing operations to apply
            to an Image.
        _meas (Dict[str, MeasureFeatures]): A dictionary where keys are string
            identifiers and values are `FeatureExtractor` objects for extracting features
            from images.
    """

    # ------------------------------------------------------------------ #
    # Pydantic fields — the constructor is generated by pydantic.
    # ------------------------------------------------------------------ #
    #
    # The pipeline takes a ``list | dict`` of operations and stores a
    # normalized ``dict``. Each collection field declares a
    # ``field_validator(mode="before")`` that runs the same list-to-dict
    # normalization as the matching ``set_*`` method (both delegate to
    # :func:`_normalize_operation_collection` so they cannot drift).
    #
    # ``desc`` is the one aliased field: it is stored under ``desc_value``
    # but accepted/serialized as ``desc`` so the docstring-fallback
    # :attr:`desc` *property* (and the legacy ``_desc`` attribute the
    # serializer reads) can keep their names.

    # validate_by_name (merged onto BaseOperation's ConfigDict) lets
    # model_validate accept the field name "desc_value" as well as the
    # "desc" alias, so a model_dump() -> model_validate() round-trip
    # works without by_alias=True (relied on by the Phase 4 serializer).
    model_config = ConfigDict(validate_by_name=True)

    name: str = Field(default_factory=lambda: str(uuid.uuid4()))
    desc_value: Optional[str] = Field(default=None, alias="desc")
    benchmark: bool = False
    verbose: bool = False
    reset: bool = False
    nrows: Optional[int] = None
    ncols: Optional[int] = None

    # ``pipe_cfgs`` is the historical constructor keyword and the JSON
    # envelope key for the operations collection; ``ops`` is the canonical
    # field name. ``AliasChoices`` accepts either at construction /
    # ``model_validate`` while ``validate_by_name=True`` keeps ``ops``
    # working too.
    ops: Dict[str, Union[ImageOperation, "ImagePipelineCore"]] = Field(
            default_factory=dict,
            validation_alias=AliasChoices("ops", "pipe_cfgs"),
    )
    meas: Dict[str, MeasureFeatures] = {}
    post: Dict[str, PostMeasurement] = {}
    filters: Dict[str, SetAnalyzer] = {}
    model: Optional[ModelFitter] = None
    # QC config: an ordered LIST of ``{instance_id, class, enabled, params}``
    # entries (not a name-keyed dict like ``filters``, and not bare
    # ``QualityCheck`` instances — the entries carry the stable
    # ``instance_id``/``enabled`` metadata the GUI per-card IDs and
    # ``review_state.json`` key off). Excluded from ``model_dump``: the
    # pipeline (de)serializer emits/reads the ``qc`` array explicitly via the
    # dedicated entry shape, so it must not also leak through the generic
    # pydantic dump.
    qc: List[QcRecipeEntry] = Field(default_factory=list, exclude=True)
    # Plot bindings are serialized through the pipeline envelope so live object
    # identity can be represented as a slot reference. Generic ``model_dump``
    # must never copy or recursively serialize the resolved plot object.
    plots: List[Any] = Field(default_factory=list, exclude=True)

    # Internal (non-config) benchmarking state — never serialized.
    _operation_times: Dict[str, float] = PrivateAttr(default_factory=dict)
    _measurement_times: Dict[str, float] = PrivateAttr(default_factory=dict)
    _operation_memory: Dict[str, float] = PrivateAttr(default_factory=dict)
    _measurement_memory: Dict[str, float] = PrivateAttr(default_factory=dict)
    _operation_rss: Dict[str, float] = PrivateAttr(default_factory=dict)
    _measurement_rss: Dict[str, float] = PrivateAttr(default_factory=dict)
    _provenance_pipeline: dict[str, str] | None = PrivateAttr(default=None)

    # Lazily-populated ipywidget UI handles used by ``LazyWidgetMixin``.
    # Mirrors the declaration on ``ImageOperation``: both classes mix in
    # ``LazyWidgetMixin`` (a plain, non-model class), so every pydantic
    # model that uses it must declare these private attributes itself.
    _ui: Any = PrivateAttr(default=None)
    _param_widgets: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _view_dropdown: Any = PrivateAttr(default=None)
    _update_button: Any = PrivateAttr(default=None)
    _output_widget: Any = PrivateAttr(default=None)
    _image_ref: Any = PrivateAttr(default=None)

    @field_validator("name", mode="before")
    @classmethod
    def _default_name(cls, value: Any) -> Any:
        """Generate a UUID4 name when ``None`` is passed explicitly.

        The ``default_factory`` covers ``name`` being omitted entirely,
        but callers such as the JSON loader pass ``name=None`` explicitly
        (legacy JSONs may have no ``name`` key). Reproduce the original
        ``__init__`` effect — ``name if name is not None else uuid4()`` —
        so an explicit ``None`` still yields a fresh UUID4 string.
        """
        if value is None:
            return str(uuid.uuid4())
        return value

    @field_validator("ops", mode="before")
    @classmethod
    def _normalize_ops(cls, value: Any) -> Any:
        """Coerce a ``list``/``dict``/``None`` of operations into a dict."""
        return _normalize_operation_collection(value, "ops")

    @field_validator("meas", mode="before")
    @classmethod
    def _normalize_meas(cls, value: Any) -> Any:
        """Coerce a ``list``/``dict``/``None`` of measurements into a dict."""
        return _normalize_operation_collection(
                value, "measurements", MeasureFeatures
        )

    @field_validator("post", mode="before")
    @classmethod
    def _normalize_post(cls, value: Any) -> Any:
        """Coerce a ``list``/``dict``/``None`` of post transforms into a dict."""
        return _normalize_operation_collection(
                value, "post", PostMeasurement
        )

    @field_validator("filters", mode="before")
    @classmethod
    def _normalize_filters(cls, value: Any) -> Any:
        """Coerce a ``list``/``dict``/``None`` of filters into a dict."""
        return _normalize_operation_collection(
                value, "filters", SetAnalyzer
        )

    @field_validator("qc", mode="before")
    @classmethod
    def _normalize_qc(cls, value: Any) -> Any:
        """Coerce a ``None``/``list`` of QC entries into a list.

        ``qc`` is always an ordered list of :class:`QcRecipeEntry`. ``None``
        (e.g. an explicit ``qc=None`` from a legacy loader) yields an empty
        list; a list passes through for pydantic to validate each entry.
        Any other type raises so a misuse fails loudly at construction.

        Args:
            value: The raw ``qc`` argument.

        Returns:
            A list of entries (empty for ``None``).

        Raises:
            TypeError: If ``value`` is neither ``None`` nor a list.
        """
        if value is None:
            return []
        if isinstance(value, list):
            return value
        raise TypeError(
                f"qc must be a list of QcRecipeEntry or None, got {type(value)}"
        )

    @field_validator("plots", mode="before")
    @classmethod
    def _normalize_plots_collection(cls, value: Any) -> Any:
        """Coerce ``None`` to an empty ordered plot list."""
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError(
                f"plots must be a list of plot objects or bindings, got {type(value)}"
            )
        return value

    @field_validator("meas")
    @classmethod
    def _refuse_shared_embedding_keys(
            cls, value: Dict[str, MeasureFeatures]
    ) -> Dict[str, MeasureFeatures]:
        """Refuse two embedders that would write one embedding table (#281 spec E2).

        A run folder holds one table per ``"<model>/<layer>/<region>"`` key, so
        two embedders of one model, layer and region -- even with different
        pooling -- would overwrite each other's table. Give them different
        models, layers or ``name`` (``rgb/grid-wells``, ``gray/grid-wells``
        and ``rgb/grid-agar`` coexist), or keep one.
        """
        owners: Dict[str, str] = {}
        for key, measurer in value.items():
            if not isinstance(measurer, MeasureEmbedding):
                continue
            payload_key = measurer.payload_key()
            if payload_key in owners:
                raise ValueError(
                    f"measurers {owners[payload_key]!r} and {key!r} would both "
                    f"write the embedding table {payload_key!r}; a run folder "
                    "holds one table per model, layer and region, so keep one "
                    "of them, or give them different names"
                )
            owners[payload_key] = key
        return value

    @model_validator(mode="after")
    def _resolve_plot_bindings(self) -> "ImagePipelineCore":
        """Resolve plots only after every regular pipeline slot is validated."""
        for key, operation in self.ops.items():
            if isinstance(operation, ImagePipelineCore) and operation.plots:
                raise ValueError(
                    f"nested pipeline operation {key!r} contains plots; nested plot "
                    "execution is not supported"
                )
        bindings = normalize_plot_bindings(
            self.plots,
            self._plot_object_registry(),
        )
        # Bypass validate_assignment to avoid recursively invoking this model
        # validator while replacing raw entries with their resolved bindings.
        object.__setattr__(self, "plots", bindings)
        return self

    # ------------------------------------------------------------------ #
    # Legacy attribute shims.
    #
    # Much of the codebase (the serializer, CLI, GUI, sweep, mixins)
    # reads the pre-pydantic protected names ``_ops``/``_meas``/...
    # These properties keep those read **and write** sites working while
    # the canonical storage is the pydantic field.
    # ------------------------------------------------------------------ #

    @property
    def desc(self) -> str:
        """Get pipeline description. Returns class docstring if no description set."""
        if self.desc_value is not None:
            return self.desc_value
        # Return the actual class's docstring (e.g., ImagePipeline's docstring)
        # This uses self.__class__.__doc__ to get the docstring of the instantiated class
        return self.__class__.__doc__ or ""

    @desc.setter
    def desc(self, value: Optional[str]) -> None:
        """Set pipeline description."""
        self.desc_value = value

    @property
    def _desc(self) -> Optional[str]:
        """Legacy alias for the raw description value (``None`` when unset)."""
        return self.desc_value

    @_desc.setter
    def _desc(self, value: Optional[str]) -> None:
        self.desc_value = value

    @property
    def _ops(self) -> Dict[str, Union[ImageOperation, "ImagePipelineCore"]]:
        """Legacy alias for the operations dict."""
        return self.ops

    @_ops.setter
    def _ops(self,
             value: Dict[str, Union[ImageOperation, "ImagePipelineCore"]]) -> None:
        self.ops = value

    @property
    def _meas(self) -> Dict[str, MeasureFeatures]:
        """Legacy alias for the measurements dict."""
        return self.meas

    @_meas.setter
    def _meas(self, value: Dict[str, MeasureFeatures]) -> None:
        self.meas = value

    @property
    def _post(self) -> Dict[str, PostMeasurement]:
        """Legacy alias for the post-measurement transforms dict."""
        return self.post

    @_post.setter
    def _post(self, value: Dict[str, PostMeasurement]) -> None:
        self.post = value

    @property
    def _filters(self) -> Dict[str, SetAnalyzer]:
        """Legacy alias for the analysis filter chain dict."""
        return self.filters

    @_filters.setter
    def _filters(self, value: Dict[str, SetAnalyzer]) -> None:
        self.filters = value

    @property
    def _model(self) -> Optional[ModelFitter]:
        """Legacy alias for the analysis endpoint model."""
        return self.model

    @_model.setter
    def _model(self, value: Optional[ModelFitter]) -> None:
        self.model = value

    @property
    def _qc(self) -> List[QcRecipeEntry]:
        """Legacy/protected alias for the QC config entry list."""
        return self.qc

    @_qc.setter
    def _qc(self, value: List[QcRecipeEntry]) -> None:
        self.qc = value

    @property
    def _plots(self) -> List[PlotBinding]:
        """Legacy-style alias for the normalized plot binding list."""
        return self.plots

    @_plots.setter
    def _plots(self, value: List[Any]) -> None:
        self.plots = value

    @property
    def _benchmark(self) -> bool:
        """Legacy alias for the benchmark flag."""
        return self.benchmark

    @_benchmark.setter
    def _benchmark(self, value: bool) -> None:
        self.benchmark = value

    @property
    def _verbose(self) -> bool:
        """Legacy alias for the verbose flag."""
        return self.verbose

    @_verbose.setter
    def _verbose(self, value: bool) -> None:
        self.verbose = value

    @property
    def _reset(self) -> bool:
        """Legacy alias for the reset flag."""
        return self.reset

    @_reset.setter
    def _reset(self, value: bool) -> None:
        self.reset = value

    @property
    def _nrows(self) -> Optional[int]:
        """Legacy alias for the soft grid-row preset."""
        return self.nrows

    @_nrows.setter
    def _nrows(self, value: Optional[int]) -> None:
        self.nrows = value

    @property
    def _ncols(self) -> Optional[int]:
        """Legacy alias for the soft grid-column preset."""
        return self.ncols

    @_ncols.setter
    def _ncols(self, value: Optional[int]) -> None:
        self.ncols = value

    def set_ops(self, ops: List[ImageOperation | ImagePipeline] | Dict[
        str, ImageOperation | ImagePipeline]):
        """
        Sets the operations to be performed. The operations can be passed as either a list of
        ImageOperation or ImagePipeline instances or a dictionary mapping operation names to
        ImageOperation or ImagePipeline instances. This method ensures that each operation in
        the list has a unique name. Raises a TypeError if the input is neither a list nor a dictionary.

        Args:
            ops (List[ImageOperation | ImagePipeline] | Dict[str, ImageOperation | ImagePipeline]):
                A list of ImageOperation or ImagePipeline objects, or a dictionary where keys are
                operation names and values are ImageOperation or ImagePipeline objects.

        Raises:
            TypeError: If the input is not a list or a dictionary.
        """
        # Assigning the field re-runs the ``_normalize_ops`` validator
        # (validate_assignment=True), so list/dict normalization here is
        # identical to construction-time normalization.
        self.ops = _normalize_operation_collection(ops, "ops")

    def set_meas(
            self, measurements: List[MeasureFeatures] | Dict[str, MeasureFeatures]
    ):
        """
        Sets the measurements to be used for further computation. The input can be either
        a list of `MeasureFeatures` objects or a dictionary with string keys and `MeasureFeatures`
        objects as values.

        The method processes the given input to construct a dictionary mapping measurement names
        to `MeasureFeatures` instances. If a list is passed, unique class names of the
        `MeasureFeatures` instances in the list are used as keys.

        Args:
            measurements (List[MeasureFeatures] | Dict[str, MeasureFeatures]): A collection
                of measurement features either as a list of `MeasureFeatures` objects, where
                class names are used as keys for dictionary creation, or as a dictionary where
                keys are predefined strings and values are `MeasureFeatures` objects.

        Raises:
            TypeError: If the `measurements` argument is neither a list nor a dictionary.
        """
        self.meas = _normalize_operation_collection(
                measurements, "measurements", MeasureFeatures
        )

    def set_post(
            self, post: List[PostMeasurement] | Dict[str, PostMeasurement]
    ):
        """Set the post-measurement transforms.

        Args:
            post: A list or dictionary of PostMeasurement objects.
                If a list, class names are used as keys.

        Raises:
            TypeError: If post is neither a list nor a dictionary.
        """
        self.post = _normalize_operation_collection(
                post, "post", PostMeasurement
        )

    def get_ops(self) -> Dict[str, Union[ImageOperation, "ImagePipelineCore"]]:
        """Get a copy of the operations dictionary.

        Returns a shallow copy to prevent accidental mutation of internal state.

        Returns:
            Dict[str, ImageOperation | ImagePipelineCore]: Dictionary mapping
                operation names to ``ImageOperation`` instances (or nested
                pipelines).
        """
        return dict(self._ops)

    def get_meas(self) -> Dict[str, MeasureFeatures]:
        """Get a copy of the measurements dictionary.

        Returns a shallow copy to prevent accidental mutation of internal state.

        Returns:
            Dict[str, MeasureFeatures]: Dictionary mapping measurement names to
                MeasureFeatures instances.
        """
        return dict(self._meas)

    def get_post(self) -> Dict[str, PostMeasurement]:
        """Get a copy of the post-measurement transforms dictionary.

        Returns a shallow copy to prevent accidental mutation of internal state.

        Returns:
            Dict[str, PostMeasurement]: Dictionary mapping post-measurement
                names to ``PostMeasurement`` instances.
        """
        return dict(self._post)

    def set_filters(
            self, filters: List["SetAnalyzer"] | Dict[str, "SetAnalyzer"]
    ) -> None:
        """Set the analysis filter chain.

        Args:
            filters: A list or dictionary of :class:`SetAnalyzer` instances. If a
                list, class names (deduplicated by suffix) are used as keys.

        Raises:
            TypeError: If ``filters`` is neither a list nor a dictionary.
        """
        self.filters = _normalize_operation_collection(
                filters, "filters", SetAnalyzer
        )

    def get_filters(self) -> Dict[str, "SetAnalyzer"]:
        """Get a copy of the analysis filter chain.

        Returns a shallow copy to prevent accidental mutation of internal state.

        Returns:
            Dict[str, SetAnalyzer]: Ordered dict mapping filter names to
                :class:`SetAnalyzer` instances. Empty when no filters configured.
        """
        return dict(self._filters)

    def set_model(self, model: Optional["ModelFitter"]) -> None:
        """Set the analysis endpoint model.

        Only one model can be configured per pipeline; assigning a new value
        replaces any prior model. Pass ``None`` to clear.

        Args:
            model: A :class:`ModelFitter` instance, or ``None`` to clear.

        Raises:
            TypeError: If ``model`` is not a :class:`ModelFitter` instance and
                not ``None``.
        """
        if model is None:
            self.model = None
            return

        if not isinstance(model, ModelFitter):
            raise TypeError(
                    f"model must be a ModelFitter instance or None, got "
                    f"{type(model).__name__}"
            )
        self.model = model

    def get_model(self) -> Optional["ModelFitter"]:
        """Get the analysis endpoint model, if configured.

        Returns:
            Optional[ModelFitter]: The configured :class:`ModelFitter` instance,
                or ``None`` when no model is set.
        """
        return self._model

    def set_qc(self, qc: Optional[List[QcRecipeEntry]]) -> None:
        """Set the QC config entry list.

        Mirrors :meth:`set_post` / :meth:`set_filters` but the QC section is
        an ordered **list** of :class:`QcRecipeEntry` (carrying stable
        ``instance_id``/``enabled`` metadata), not a name-keyed dict.

        Args:
            qc: A list of :class:`QcRecipeEntry`, or ``None`` to clear.

        Raises:
            TypeError: If ``qc`` is neither a list nor ``None`` (raised by
                the ``_normalize_qc`` validator on assignment).
        """
        self.qc = qc if qc is not None else []

    def get_qc(self) -> List[QcRecipeEntry]:
        """Get a copy of the QC config entry list.

        Returns a shallow copy so callers cannot mutate the pipeline's
        internal list by appending/removing. The entries themselves are
        shared (they are lightweight config dataclasses); ``run_qc`` and the
        GUI only read them and instantiate fresh checks from their params.

        Returns:
            List[QcRecipeEntry]: Ordered QC config entries. Empty when no
                checks are configured.
        """
        return list(self._qc)

    def set_plots(self, plots: Optional[List[Any]]) -> None:
        """Set and normalize configured plot bindings.

        Args:
            plots: Plot-capable objects or explicit bindings. ``None`` clears
                the configured plots.
        """
        values = plots if plots is not None else []
        bindings = normalize_plot_bindings(
            values,
            self._plot_object_registry(),
        )
        object.__setattr__(self, "plots", bindings)

    def get_plots(self) -> List[PlotBinding]:
        """Return a shallow copy of the normalized plot bindings."""
        return list(self._plots)

    def _plot_object_registry(self) -> dict[tuple[str, str | None], Any]:
        """Return the identity registry used by plot binding normalization."""
        registry: dict[tuple[str, str | None], Any] = {}
        for slot, values in (
            ("ops", self.ops),
            ("meas", self.meas),
            ("post", self.post),
            ("filters", self.filters),
        ):
            registry.update(
                ((slot, key), value) for key, value in values.items()
            )
        if self.model is not None:
            registry[("model", None)] = self.model
        registry.update(
            (("qc", entry.instance_id), entry) for entry in self.qc
        )
        return registry

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the analysis chain (filters then model) against an aggregate frame.

        Applies each filter in order — each transforms a DataFrame into another
        DataFrame — then runs the configured terminal model to produce a fit
        summary (typically one row per group).

        The expected input is the post-applied, aggregated DataFrame the CLI
        seeds into ``measurements.parquet``. ``analyze`` does **not** apply
        post itself: by default :meth:`measure` runs ``self._post`` before
        returning, and the CLI applies post explicitly to a copy of the
        aggregated master before invoking ``analyze``. Callers passing
        ``apply_post=False`` to :meth:`measure` are responsible for applying
        post (or accepting that filters/model see pre-post data) before
        calling ``analyze``.

        Args:
            df: The aggregate measurements DataFrame.

        Returns:
            pd.DataFrame: The model-fit output (one row per group, plus shared
                :class:`MODEL_METRICS` columns for fit quality).

        Raises:
            ValueError: If no model is configured. Configure via
                :meth:`set_model` (or pass ``model=`` at construction).
        """
        if self._model is None:
            raise ValueError(
                    "pipeline has no analysis model configured; assign a "
                    "ModelFitter via set_model() or pass model= at construction"
            )

        current = df
        for key, flt in self._filters.items():
            logger.debug("Running analysis filter: %s", key)
            current = flt.analyze(current)
        return self._model.analyze(current)

    def _analyze_steps(
            self, df: pd.DataFrame
    ) -> List[Tuple[str, pd.DataFrame]]:
        """Run the analysis chain step by step, returning per-step outputs.

        Internal helper for the analysis GUI's live preview — exposes the
        intermediate frame after each filter and the model fit so each section
        in the stepper can render its own preview without re-running upstream
        steps from scratch. Not part of the public API; use :meth:`analyze`
        for end-to-end runs.

        Args:
            df: The aggregate measurements DataFrame.

        Returns:
            List[Tuple[str, pd.DataFrame]]: One ``(label, df)`` per step. The
                label matches the key in :attr:`_filters` for filter steps,
                and the model class name for the terminal entry. When no
                model is configured, only filter entries are returned.
        """
        steps: List[Tuple[str, pd.DataFrame]] = []
        current = df
        for key, flt in self._filters.items():
            current = flt.analyze(current)
            steps.append((key, current))
        if self._model is not None:
            fit = self._model.analyze(current)
            steps.append((type(self._model).__name__, fit))
        return steps

    @staticmethod
    def _make_unique(class_names):
        """
        Ensures uniqueness of strings in the given list by appending numeric suffixes when duplicates are
        found. If duplicates exist, subsequent occurrences of the duplicate string are modified by adding a
        numeric suffix to make them unique.

        Args:
            class_names (List[str]): A list of strings where duplicates may exist.

        Returns:
            List[str]: A new list of strings where each string is guaranteed to be unique.

        Raises:
            None
        """
        seen = {}
        result = []

        for s in class_names:
            if s not in seen:
                seen[s] = 0
                result.append(s)
            else:
                seen[s] += 1
                new_s = f"{s}_{seen[s]}"
                while new_s in seen:
                    seen[s] += 1
                    new_s = f"{s}_{seen[s]}"
                seen[new_s] = 0
                result.append(new_s)

        return result

    @staticmethod
    def _get_process_rss_mb() -> float:
        """Return current process RSS in megabytes.

        Returns:
            float: Resident set size in MB, or ``nan`` if unavailable.
        """
        try:
            import psutil

            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            return float("nan")

    def _run_operations(
            self,
            img: Image,
            on_op_complete: Optional[
                Callable[
                    [int, str, Image, Union[ImageOperation, "ImagePipelineCore"]],
                    None,
                ]
            ] = None,
    ) -> None:
        """Execute all queued operations on *img* in order.

        Args:
            img: The image to process (modified in place).
            on_op_complete: Optional callback invoked after each successful
                operation with ``(index, op_name, img, operation)``.
        """
        # Reset operation times and memory for new apply run if benchmarking
        if self._benchmark:
            self._operation_times = {}
            self._operation_memory = {}
            self._operation_rss = {}

        # Create progress bar if verbose and benchmark are enabled
        if self._benchmark and self._verbose:
            has_tqdm = importlib.util.find_spec("tqdm") is not None
            if has_tqdm:
                from tqdm import tqdm

                total_ops = len(self._ops)
                pbar = tqdm(
                        total=total_ops, desc="Applying operations", file=sys.stdout
                )
            else:
                print("Applying operations...")
        else:
            has_tqdm = False

        for i, (key, operation) in enumerate(self._ops.items()):
            logger.debug("Applying operation [%d/%d]: %s", i + 1, len(self._ops), key)
            try:
                # Update progress bar description with current operation
                if self._benchmark and self._verbose:
                    if has_tqdm:
                        pbar.set_description(f"Operation: {key}")
                    else:
                        print(f"  Applying operation: {key}")

                # Measure execution time and memory if benchmarking is enabled
                if self._benchmark:
                    rss_before = self._get_process_rss_mb()
                    start_time = time.time()

                sig = inspect.signature(operation.apply)

                apply_params = {}
                if "inplace" in sig.parameters:
                    apply_params["inplace"] = True

                if "reset" in sig.parameters:
                    apply_params["reset"] = (
                        False  # Prevents intermediate pipelines from resetting progress
                    )

                # Propagate benchmark flag to nested pipelines
                nested_was_benchmarking = None
                if self._benchmark and isinstance(operation, ImagePipelineCore):
                    nested_was_benchmarking = operation._benchmark
                    operation._benchmark = True

                # Apply actual operation under its configured, nestable key path.
                from phenotypic._core._provenance import pipeline_step

                with pipeline_step(key):
                    operation.apply(img, **apply_params)

                # Restore nested pipeline benchmark flag
                if nested_was_benchmarking is not None and isinstance(
                        operation, ImagePipelineCore
                ):
                    operation._benchmark = nested_was_benchmarking

                # Store execution time and memory if benchmarking is enabled
                if self._benchmark:
                    self._operation_times[key] = time.time() - start_time
                    rss_after = self._get_process_rss_mb()
                    self._operation_memory[key] = rss_after - rss_before
                    self._operation_rss[key] = rss_after

                    if self._verbose:
                        delta = self._operation_memory[key]
                        delta_str = f"{delta:+.1f} MB"
                        if has_tqdm:
                            pbar.set_postfix(
                                    time=f"{self._operation_times[key]:.4f}s",
                                    mem=delta_str,
                            )
                            pbar.update(1)
                        else:
                            print(
                                    f"    Completed in {self._operation_times[key]:.4f} seconds"
                                    f" ({delta_str})"
                            )

                if on_op_complete is not None:
                    on_op_complete(i, key, img, operation)

            except Exception as exc:
                if self._benchmark and self._verbose and has_tqdm:
                    pbar.close()
                op_class = type(operation).__name__
                raise RuntimeError(
                        f"[{op_class}] (step {i + 1}/{len(self._ops)}, "
                        f"key='{key}'): {exc}"
                ) from exc

        # Close the progress bar if it exists
        if self._benchmark and self._verbose and has_tqdm:
            pbar.close()

    def reference_columns(self, *, images_only: bool = False) -> dict[str, tuple[str, ...]]:
        """Metadata columns each reference-metadata operation reads, tree-wide.

        Args:
            images_only: Return only columns whose values name images.

        Returns:
            ``{tree_path: columns}``, the path spelled as ``find_operations``
            spells it and joined with ``/``. Empty when the pipeline needs no
            reference metadata.
        """
        from phenotypic.abc_._ref_metadata import RefMetadata
        from phenotypic.sdk_._operation_tree import find_operations

        found: dict[str, tuple[str, ...]] = {}
        for path, op in find_operations(self, lambda o: isinstance(o, RefMetadata)):
            columns = op._ref_image_columns() if images_only else op._ref_columns()
            if columns:
                found["/".join(path)] = columns
        return found

    def apply(
            self, image: Image, inplace: bool = False, reset: Optional[bool] = None
    ) -> Union[GridImage, Image]:
        """
        The class provides an interface to process and apply a series of operations on
        an Image. The operations are maintained in a queue and executed sequentially
        when applied to the given Image.

        Args:
            image (Image): The arr Image to be processed. The type `Image` refers to
                an instance of the Image object to which transformations are applied.
            inplace (bool, optional): A flag indicating whether to apply the
                transformations directly on the provided Image (`True`) or create a
                copy of the Image before performing transformations (`False`). Defaults
                to `False`.
            reset (bool, optional): Whether to reset the image before applying the pipeline.
                If None (default), uses the pipeline's reset setting from __init__.
                If explicitly set to True or False, overrides the pipeline setting.

        Warns:
            DetectionClearedWarning: Once per call, before any step runs, when
                an image enhancer comes after an object detector in the run
                order of ``ops`` (nested pipelines included). The steps still
                all run.
        """
        from phenotypic._core._provenance import provenance_application

        with step_order_checked(self, stacklevel=2):
            effective_reset = reset if reset is not None else self._reset
            img = image if inplace else image.copy()
            with provenance_application(img, pipeline=self._provenance_pipeline):
                if effective_reset:
                    img.reset()
                self._run_operations(img)
        return img

    def apply_with_intermediates(
            self,
            image: Image,
            inplace: bool = False,
            reset: Optional[bool] = None,
            output_dir: Optional[Union[str, Path]] = None,
            *,
            full_layers: bool = False,
    ) -> IntermediateResult:
        """Apply the pipeline and capture a snapshot of the image after each operation.

        Behaves identically to :meth:`apply` (respecting *inplace*, *reset*,
        benchmark timing, and verbose/tqdm progress) but additionally records
        the image state after every operation completes.

        Args:
            image: The input image to process.
            inplace: If ``True`` the image is modified in place; otherwise a
                copy is made first.  Defaults to ``False``.
            reset: Whether to reset the image before applying operations.
                ``None`` (default) uses the pipeline-level setting.
            output_dir: Optional directory path.  When provided, each
                intermediate image is persisted to a ``*.ome.zarr`` store
                inside this directory (created automatically) and the
                corresponding dict value is set to ``None`` to conserve memory.
                When ``None``, intermediates are kept in memory as ``Image``
                copies.
            full_layers: When ``True`` and *output_dir* is set, each
                non-read-only operation's full image state is written as a
                complete snapshot via ``save2zarr`` (every series + the objmap
                label + class/grid metadata) instead of the delta layout. Used
                by the builder's node-preview cache so any node's store
                reconstructs a faithful ``Image``/``GridImage``. Defaults to
                ``False``.

        Returns:
            IntermediateResult: A named tuple containing the final image and a
            dictionary mapping operation names to intermediate snapshots (or
            ``None`` when *output_dir* is used).
        """
        effective_reset = reset if reset is not None else self._reset
        img = image if inplace else image.copy()
        if effective_reset:
            img.reset()

        from phenotypic._core._provenance import (
            provenance_application,
            set_provenance_status,
            validate_provenance_journal,
        )

        validate_provenance_journal(img._metadata.provenance_journal)
        application_count = len(
            img._metadata.provenance_journal["applications"]
        )
        owns_application = False

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        intermediates: Dict[str, Optional[Image]] = {}

        if output_dir is not None:
            # Save initial base (pre-pipeline state)
            if full_layers:
                img.copy().save2zarr(output_dir / "base_00.ome.zarr")
            else:
                _all_layers = ("rgb", "gray", "detect_mat", "objmap")
                img.copy().save_intermediate_zarr(
                        output_dir / "base_00.ome.zarr", layers=_all_layers,
                )

        def _detached_snapshot(current: Image) -> Image:
            """Copy a snapshot, closing only an application owned here."""
            snapshot = current.copy()
            if owns_application:
                set_provenance_status(snapshot, "complete")
            return snapshot

        def _capture(
                i: int,
                key: str,
                current: Image,
                operation: Union[ImageOperation, "ImagePipelineCore"],
        ) -> None:
            if output_dir is not None:
                layers = _layers_modified_by(operation)

                if layers is None:
                    # Read-only op (MeasureFeatures): no file
                    intermediates[key] = None
                elif full_layers:
                    # Faithful full snapshot (every series + the label + class
                    # and grid state), so any node's store reconstructs an
                    # Image/GridImage on its own.
                    _detached_snapshot(current).save2zarr(
                            output_dir / f"{i:02d}_{key}.ome.zarr"
                    )
                    intermediates[key] = None
                elif len(layers) == 4:
                    # Corrector: emit a new base with all layers
                    _detached_snapshot(current).save_intermediate_zarr(
                            output_dir / f"base_{i:02d}.ome.zarr", layers=layers,
                    )
                    intermediates[key] = None
                else:
                    # Delta: only the modified layers, plus the `gray` primary
                    # series `save_intermediate_zarr` always co-writes -- a
                    # store without one has no anchor for its label group or
                    # its OME projection.
                    _detached_snapshot(current).save_intermediate_zarr(
                            output_dir / f"{i:02d}_{key}.ome.zarr", layers=layers,
                    )
                    intermediates[key] = None
            else:
                intermediates[key] = _detached_snapshot(current)

        with step_order_checked(self, stacklevel=2), provenance_application(
                img, pipeline=self._provenance_pipeline
        ):
            owns_application = len(
                img._metadata.provenance_journal["applications"]
            ) == application_count + 1
            self._run_operations(img, on_op_complete=_capture)
        return IntermediateResult(image=img, intermediates=intermediates)

    def measure(
            self,
            image: Image,
            include_metadata: bool = True,
            apply_post: bool = True,
    ) -> pd.DataFrame:
        """
        Measures properties of a given image and optionally includes metadata. The method performs
        measurements using a set of predefined measurement operations. If benchmarking is enabled,
        the execution time of each measurement is recorded. When verbose mode is active, detailed
        logging of the measurement process is displayed. A progress bar is used to track progress
        if the tqdm library is available.

        **Embedders are not run here.** A
        :class:`~phenotypic.abc_.MeasureEmbedding` in ``meas`` writes its own
        table rather than columns of this frame, so ``measure()`` skips it and
        its output never has an ``embedding`` column; :meth:`embed` runs it.
        A CLI per-image writer calls both and writes one run folder.

        .. versionchanged:: 0.21.0
           Raises :class:`~phenotypic.sdk_.exceptions_.MeasurementConflictError`
           when two measurement tables give a colony different values for a
           column they share. Earlier versions dropped those colonies
           silently: a ``GridImage`` measured by a pipeline whose ``nrows``/``ncols``
           preset laid out a different grid lost all or nearly all of them.
           Agreeing tables give the same output as before, except that a
           shared column holding NaN in both is no longer repeated under a
           ``_merged`` suffix.

        Args:
            image (Image): The image object for which measurements are performed. It must support
                the `info` method and optionally a `grid` or `objects` attribute.
            include_metadata (bool, optional): Indicates whether metadata should be included in
                the measurements. Defaults to True.
            apply_post (bool, optional): Whether to apply the configured
                :class:`PostMeasurement` operations to the merged frame before
                returning. Defaults to True. Pass ``False`` to obtain the
                pre-post merged DataFrame — useful when the caller (e.g. the
                CLI) wants to persist a clean copy and apply post separately.

        Returns:
            pd.DataFrame: A DataFrame containing the results of all performed measurements combined
                on the same index. Columns are ordered as
                ``[metadata] -> [measurements] -> [Metadata_] -> [info block]``:
                user/experimental ``Metadata*`` columns first (in canonical REMBI
                order, present only when ``include_metadata`` is True), then the
                measurement columns, then the framework ``Metadata_*``
                bookkeeping block (per-image provenance: ``UUID``, ``ImageName``,
                ``BitDepth``, …), then the per-object image-info block
                (``Object_Label`` followed by the ``Bbox_*`` / ``Grid_*`` geometry
                columns) last.

        Raises:
            Exception: An exception is raised if a measurement operation fails while being
                applied to the image.
            MeasurementConflictError: If two measurement tables give any colony
                different values for a column they share. The usual cause is a
                ``GridImage`` whose grid differs from the one the pipeline's
                ``nrows``/``ncols`` preset (or an explicit grid finder) lays
                out; give both the same grid, or leave ``nrows``/``ncols`` off
                the pipeline. A ``ValueError`` subclass, from
                :mod:`phenotypic.sdk_.exceptions_`.
        """
        # Reset measurement times and memory for new measure run if benchmarking
        if self._benchmark:
            self._measurement_times = {}
            self._measurement_memory = {}
            self._measurement_rss = {}

        meas_to_run: Dict[str, MeasureFeatures] = {
            key: measurement
            for key, measurement in self._build_measurement_run_order().items()
            if not isinstance(measurement, MeasureEmbedding)
        }

        # Print message if verbose and benchmark are enabled
        if self._benchmark and self._verbose:
            print("Measuring image properties...")

        measurements = []
        # Create progress bar if verbose and benchmark are enabled
        if self._benchmark and self._verbose:
            has_tqdm = importlib.util.find_spec("tqdm") is not None
            if has_tqdm:
                from tqdm import tqdm

                # Create a tqdm instance without items to manually update it
                total_measurements = len(meas_to_run)
                pbar = tqdm(
                        total=total_measurements,
                        desc="Applying measurements",
                        file=sys.stdout,
                )
            else:
                # If tqdm is not available, fall back to simple printing
                print("Applying measurements...")
        else:
            has_tqdm = False

        # perform measurements
        for i, (key, measurement) in enumerate(meas_to_run.items()):
            logger.debug("Running measurement [%d/%d]: %s", i + 1, len(meas_to_run),
                         key)
            try:
                # Update progress bar description with current measurement
                if self._benchmark and self._verbose:
                    if has_tqdm:
                        pbar.set_description(f"Measurement: {key}")
                    else:
                        print(f"  Applying measurement: {key}")

                # Measure execution time and memory if benchmarking is enabled
                if self._benchmark:
                    rss_before = self._get_process_rss_mb()
                    start_time = time.time()

                    # Measurement is taken here
                    measurements.append(measurement.measure(image))
                    self._measurement_times[key] = time.time() - start_time
                    rss_after = self._get_process_rss_mb()
                    self._measurement_memory[key] = rss_after - rss_before
                    self._measurement_rss[key] = rss_after

                    # Print execution time if verbose and benchmark are enabled
                    if self._verbose:
                        delta = self._measurement_memory[key]
                        delta_str = f"{delta:+.1f} MB"
                        if has_tqdm:
                            pbar.set_postfix(
                                    time=f"{self._measurement_times[key]:.4f}s",
                                    mem=delta_str,
                            )
                            pbar.update(1)
                        else:
                            print(
                                    f"    Completed in {self._measurement_times[key]:.4f} seconds"
                                    f" ({delta_str})"
                            )
                else:
                    measurements.append(measurement.measure(image))
            except Exception as exc:
                if self._benchmark and self._verbose and has_tqdm:
                    pbar.close()
                meas_class = type(measurement).__name__
                raise RuntimeError(
                        f"[{meas_class}] (step {i + 1}/{len(self._meas)}, "
                        f"key='{key}'): {exc}"
                ) from exc

            # Get image info and measure time/memory if benchmarking is enabled
        if self._benchmark:
            rss_before = self._get_process_rss_mb()
            start_time = time.time()

            measurements.append(self._get_image_info(image=image,
                                                     include_metadata=False))

            self._measurement_times["image_info"] = time.time() - start_time
            rss_after = self._get_process_rss_mb()
            self._measurement_memory["image_info"] = rss_after - rss_before
            self._measurement_rss["image_info"] = rss_after

            # Print execution time if verbose and benchmark are enabled
            if self._verbose:
                delta = self._measurement_memory["image_info"]
                print(
                        f"  Image info: {self._measurement_times['image_info']:.4f} seconds"
                        f" ({delta:+.1f} MB)"
                )
        else:
            measurements.append(self._get_image_info(image=image,
                                                     include_metadata=False))

        # Close the progress bar if it exists
        if self._benchmark and self._verbose and has_tqdm:
            pbar.close()

        df = self._merge_on_object_labels(
                measurements,
                sources=[
                    *meas_to_run,
                    "image.grid.info()" if hasattr(image, "grid") else "image.objects.info()",
                ],
                advice=lambda columns: self._measurement_conflict_advice(
                        image, meas_to_run, columns
                ),
        )

        # Metadata (and, downstream, external-joined metadata) belongs at the
        # front, ahead of the measurements; the info block stays last. Ordering
        # is delegated to the shared canonical helper.
        if include_metadata:
            df = image.metadata.insert_metadata(df)
        df = self._order_measurement_columns(df)

        # Apply post-measurement transforms
        if apply_post:
            for key, post_op in self._post.items():
                logger.debug("Running post-measurement transform: %s", key)
                df = post_op.apply(df)

        return df

    def embed(
        self, image: Image, *, export_series: str | None = None
    ) -> Dict[str, "EmbeddingPayload"]:
        """Run the pipeline's embedders on *image* and return their tables.

        The counterpart of :meth:`measure`, which skips every
        :class:`~phenotypic.abc_.MeasureEmbedding` in ``meas``: this runs
        **only** those, in ``meas`` order. Each returns one table, which a
        store writer puts in the pipeline's run folder as
        ``tables/<run>/embeddings/<model>/<layer>/<region>/table.parquet``
        (#281 spec D1). A CLI per-image writer calls both methods and writes
        one run folder. Post-measurement ops never see embeddings.

        Args:
            image: The image after :meth:`apply`. An objects embedder needs its
                objmap; a grid embedder does not.
            export_series: The primary series being written by a single-series
                export. Defaults to the image's own primary series.

        Returns:
            ``{"<model>/<layer>/<region>": EmbeddingPayload}``, one per embedder;
            empty when the pipeline has none. Two embedders never share a key
            (refused when the pipeline is built).

        Raises:
            RuntimeError: Naming the embedder and its ``meas`` key, when it
                fails.
            MemoryError: Re-raised unwrapped, as is torch's
                ``OutOfMemoryError``: running out of memory is the node's
                state, not the image's, so the CLI does not record the image
                as a terminal failure.

        Examples:
            >>> from phenotypic import ImagePipeline
            >>> from phenotypic.data import load_synth_yeast_plate
            >>> from phenotypic.measure import MeasureSize
            >>> pipe = ImagePipeline(meas={"size": MeasureSize()})
            >>> pipe.embed(load_synth_yeast_plate())
            {}
        """
        payloads: Dict[str, EmbeddingPayload] = {}
        embedders = [
            (key, measurement)
            for key, measurement in self._meas.items()
            if isinstance(measurement, MeasureEmbedding)
        ]
        for i, (key, embedder) in enumerate(embedders):
            logger.debug("Running embedder [%d/%d]: %s", i + 1, len(embedders), key)
            try:
                if export_series is None:
                    payload = embedder.payload(image)
                else:
                    payload = embedder.payload(image, export_series=export_series)
            except Exception as exc:
                # Out of memory is the node's state, not the image's: never
                # wrapped, so the CLI records no terminal failure (review M7).
                if is_out_of_memory(exc):
                    raise
                raise RuntimeError(
                        f"[{type(embedder).__name__}] (embedder {i + 1}/"
                        f"{len(embedders)}, key='{key}'): {exc}"
                ) from exc
            payloads[payload.key] = payload
        return payloads

    @staticmethod
    def _get_image_info(image: Image, include_metadata: bool) -> pd.DataFrame:
        return (image.grid.info(include_metadata=include_metadata)
                if hasattr(image, "grid")
                else image.objects.info(include_metadata=include_metadata))

    @staticmethod
    def _order_measurement_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Order columns as ``[metadata] -> [measurements] -> [Metadata_] -> [info]``.

        Delegates to the single source of truth
        :func:`phenotypic.sdk_.order_measurement_columns`, shared with the polars
        mirror path, so both surfaces agree on the cluster/definition ordering and
        the ``Metadata_``-after-measurements placement.

        Args:
            df: The merged measurement DataFrame.

        Returns:
            pd.DataFrame: *df* with columns reordered; rows/index unchanged.
        """
        from phenotypic.sdk_ import order_measurement_columns

        return df[order_measurement_columns(list(df.columns))]

    def _build_measurement_run_order(self) -> Dict[str, MeasureFeatures]:
        """Return the measurements to execute for this ``measure()`` call.

        Returns a copy of ``self._meas`` with one optional addition: when both
        ``self._nrows`` and ``self._ncols`` are set and no existing measurement
        is an instance of :class:`GridFinder`, a ``CenteredAutoGridFinder`` configured
        with the preset is prepended so it runs before downstream grid-aware
        measurements. The persistent ``self._meas`` mapping is never mutated,
        which keeps repeat ``measure()`` calls idempotent and serialization
        unaffected.

        Returns:
            Dict[str, MeasureFeatures]: Ordered measurement dict for this run.
        """
        if self._nrows is None or self._ncols is None:
            return self._meas

        # Lazy imports to avoid circular dependency with phenotypic.grid.
        from phenotypic.abc_ import GridFinder
        from phenotypic.grid import CenteredAutoGridFinder

        if any(isinstance(m, GridFinder) for m in self._meas.values()):
            return self._meas

        injected_key = (
            "CenteredAutoGridFinder"
            if "CenteredAutoGridFinder" not in self._meas
            else "_CenteredAutoGridFinder_preset"
        )
        run_order: Dict[str, MeasureFeatures] = {
            injected_key: CenteredAutoGridFinder(nrows=self._nrows, ncols=self._ncols),
        }
        run_order.update(self._meas)
        return run_order

    def apply_and_measure(
            self,
            image: Image,
            inplace: bool = False,
            reset: Optional[bool] = None,
            include_metadata: bool = True,
            apply_post: bool = True,
    ) -> pd.DataFrame:
        """
        Applies processing to the given image and measures the results.

        This function first applies a processing method to the supplied image,
        adjusting it based on the given parameters. After processing, the
        resulting image is measured, and a DataFrame containing the measurement
        data is returned.

        Args:
            image (Image): The image to process and measure.
            inplace (bool): Whether to modify the original image directly or
                work on a copy. Default is False.
            reset (bool, optional): Whether to reset any previous processing on the image
                before applying the current method. If None (default), uses the pipeline's
                reset setting. If explicitly set, overrides the pipeline setting.
            include_metadata (bool): Whether to include metadata in the
                measurement results. Default is True.
            apply_post (bool): Forwarded to :meth:`measure`. When ``False``,
                the returned DataFrame skips :class:`PostMeasurement` ops.
                Defaults to True.

        Returns:
            pd.DataFrame: A DataFrame containing measurement data for the
            processed image.
        """
        # Checked here as well as in ``apply`` so the warning points at the
        # caller of ``apply_and_measure``; the inner ``apply`` then skips.
        with step_order_checked(self, stacklevel=2):
            img = self.apply(image=image, inplace=inplace, reset=reset)
        return self.measure(
                image=img,
                include_metadata=include_metadata,
                apply_post=apply_post,
        )

    def summary(self) -> pd.DataFrame:
        """List the steps this pipeline runs, before any image is loaded.

        One row per step, in run order: the ``ops`` chain, then the
        measurers in the order :meth:`measure` runs them. Use it to check a
        pipeline before a long run -- that the steps are in the intended order
        (enhancement before detection), and that each parameter you meant to
        change differs from its default. Nothing is applied and no image is
        needed; the CLI's ``--dry-run`` prints this table.

        When the pipeline's ``nrows`` and ``ncols`` are both set and ``meas``
        holds no grid finder, :meth:`measure` adds a ``CenteredAutoGridFinder``
        with that shape before the other measurers, and it is listed here as
        ``meas:CenteredAutoGridFinder``. Its ``changed`` cell is empty when
        the preset is 8 × 12, the finder's own default.

        A pipeline nested in ``ops`` is expanded into its own steps, each
        named by its path (``inner/BlurGauss``). Its ``meas`` are not listed,
        because a nested pipeline's ``apply`` runs only its ``ops``. Any other
        operation is one row, even one that holds operations (a
        ``CompositeDetector``); those appear in its ``changed`` cell. So a
        step inside a composite operation's own branches, such as
        ``CompositeDetector/ops[0]/BlurGauss``, is not a row of its own: it
        sits inside its composite's row, and a message naming that path
        refers to that row.

        Returns:
            pd.DataFrame: One row per step, with columns:

            - ``step``: the step's path in the pipeline. A list of operations
              is keyed by class name; a measurer is ``meas:<key>``.
            - ``slot``: ``ops`` or ``meas``.
            - ``operation``: the class name.
            - ``module``: the ``phenotypic`` subpackage, such as ``enhance``
              or ``detect``.
            - ``writes``: the image layers the step writes, decided by its
              kind (an enhancer ``detect_mat``; a detector or refiner
              ``objmask, objmap``; a corrector every layer), or ``table`` for
              a measurer. Empty when the kind declares none. An enhancer's
              write of ``detect_mat`` also clears any detected objects, so an
              enhancer after a detector erases them; PhenoTypic warns when a
              pipeline does that (``DetectionClearedWarning``).
            - ``changed``: every parameter that differs from a
              default-constructed instance of the same class, as
              ``name=value``, comma-separated; empty when none does. A value
              the class derives from its other parameters therefore shows only
              when it differs from what the defaults derive. A class that
              needs arguments to construct is compared with its declared
              defaults instead.

        Example:
            >>> from phenotypic import ImagePipeline
            >>> from phenotypic.data import load_synth_yeast_plate
            >>> from phenotypic.detect import OtsuDetector
            >>> from phenotypic.enhance import BlurGauss
            >>> from phenotypic.measure import MeasureSize
            >>> from phenotypic.refine import RemoveSmallObjects
            >>> pipeline = ImagePipeline(
            ...     ops=[BlurGauss(sigma=3.0), OtsuDetector(), RemoveSmallObjects()],
            ...     meas=[MeasureSize()],
            ... )
            >>> table = pipeline.summary()
            >>> list(table["step"])
            ['BlurGauss', 'OtsuDetector', 'RemoveSmallObjects', 'meas:MeasureSize']
            >>> list(table["writes"])
            ['detect_mat', 'objmask, objmap', 'objmask, objmap', 'table']
            >>> list(table["changed"])
            ['sigma=3.0', '', '', '']

            Only ``sigma`` was changed from its default (2.0). The summary
            reads the pipeline and does not alter it, so the same pipeline
            then runs on a plate:

            >>> plate = load_synth_yeast_plate()
            >>> pipeline.apply(plate).num_objects > 0
            True
        """
        from phenotypic._core._pipeline_parts._pipeline_summary import (
            summarize_pipeline,
        )

        return summarize_pipeline(self)

    def benchmark_results(self) -> pd.DataFrame:
        """Return execution times and memory usage for operations and measurements.

        This method should be called after applying the pipeline on an image to get
        the execution times and memory consumption of the different processes.

        When an operation is itself an ``ImagePipelineCore`` (nested pipeline),
        its sub-operations are expanded as indented sub-rows beneath the parent
        entry with names like ``"ParentOp > ChildOp"``.

        Returns:
            pd.DataFrame: A DataFrame with columns ``Process Type``,
                ``Process Name``, ``Execution Time (s)``, ``Memory Delta (MB)``,
                and ``RSS After (MB)``.
        """
        columns = [
            "Process Type",
            "Process Name",
            "Execution Time (s)",
            "Memory Delta (MB)",
            "RSS After (MB)",
        ]

        data: List[Dict[str, object]] = []

        # Add operation rows (with nested expansion)
        for op_name, op_time in self._operation_times.items():
            data.append({
                "Process Type"      : "Operation",
                "Process Name"      : op_name,
                "Execution Time (s)": op_time,
                "Memory Delta (MB)" : self._operation_memory.get(op_name, float("nan")),
                "RSS After (MB)"    : self._operation_rss.get(op_name, float("nan")),
            })

            # Expand nested pipeline sub-operations
            operation = self._ops.get(op_name)
            if (
                    isinstance(operation, ImagePipelineCore)
                    and operation._operation_times
            ):
                for sub_name, sub_time in operation._operation_times.items():
                    data.append({
                        "Process Type"      : "Operation",
                        "Process Name"      : f"  {op_name} > {sub_name}",
                        "Execution Time (s)": sub_time,
                        "Memory Delta (MB)" : operation._operation_memory.get(
                                sub_name, float("nan")
                        ),
                        "RSS After (MB)"    : operation._operation_rss.get(
                                sub_name, float("nan")
                        ),
                    })

        # Add measurement rows
        for meas_name, meas_time in self._measurement_times.items():
            data.append({
                "Process Type"      : "Measurement",
                "Process Name"      : meas_name,
                "Execution Time (s)": meas_time,
                "Memory Delta (MB)" : self._measurement_memory.get(
                        meas_name, float("nan")
                ),
                "RSS After (MB)"    : self._measurement_rss.get(
                        meas_name, float("nan")
                ),
            })

        if not data:
            return pd.DataFrame(columns=columns)

        df = pd.DataFrame(data)

        # Total row: sum top-level times and deltas only (exclude sub-rows)
        top_level_mask = ~df["Process Name"].str.startswith("  ")
        total_time = df.loc[top_level_mask, "Execution Time (s)"].sum()
        total_delta = df.loc[top_level_mask, "Memory Delta (MB)"].sum()
        # RSS After for total: last top-level RSS value
        top_level_rss = df.loc[top_level_mask, "RSS After (MB)"]
        final_rss = top_level_rss.iloc[-1] if len(top_level_rss) > 0 else float("nan")

        total_row = pd.DataFrame([{
            "Process Type"      : "Total",
            "Process Name"      : "All Processes",
            "Execution Time (s)": total_time,
            "Memory Delta (MB)" : total_delta,
            "RSS After (MB)"    : final_rss,
        }])
        df = pd.concat([df, total_row], ignore_index=True)

        return df

    @staticmethod
    def _merge_on_object_labels(
            dataframes_list: List[pd.DataFrame],
            sources: Optional[List[str]] = None,
            advice: Optional[Callable[[Tuple[str, ...]], str]] = None,
    ) -> pd.DataFrame:
        """Inner-join measurement tables on ``Object_Label``, keeping shared columns once.

        A column present in more than one table (the ``Bbox_*`` geometry, the
        ``Grid_*`` assignment) is kept from the first table that has it, after
        checking that every colony both tables carry has the same value in
        each: rows are aligned on ``Object_Label`` first, values are compared
        exactly (the shared columns are computed by the same code from the same
        object map, so no float tolerance is applied), and NaN in both tables
        counts as the same value. A colony that only one table reports is
        dropped by the inner join, as before.

        Args:
            dataframes_list: The tables to merge, in run order. A table indexed
                by ``Object_Label`` is reset to carry it as a column.
            sources: One name per table, used in the error message. Defaults to
                ``table 1``, ``table 2``, ...
            advice: Called with the conflicting columns to produce the remedy
                appended to the error message. Defaults to a generic remedy.

        Returns:
            One row per colony present in every table: the first table's
            columns, then each later table's columns that no earlier table had.

        Raises:
            ValueError: If no DataFrames are provided.
            MeasurementConflictError: If two tables give any colony different
                values for a shared column.
        """
        if not dataframes_list or not all(
                [isinstance(x, pd.DataFrame) for x in dataframes_list]
        ):
            raise ValueError("No DataFrames provided")
        if sources is None:
            sources = [f"table {i + 1}" for i in range(len(dataframes_list))]

        new_df = dataframes_list[0]
        if new_df.index.name == OBJECT.LABEL:
            new_df = new_df.reset_index(drop=False)
        owner = {column: sources[0] for column in new_df.columns}

        for source, df in zip(sources[1:], dataframes_list[1:]):
            if df.index.name == OBJECT.LABEL:
                df = df.reset_index(drop=False)
            shared = [
                column
                for column in new_df.columns
                if column != OBJECT.LABEL and column in df.columns
            ]
            if shared:
                ImagePipelineCore._refuse_conflicting_shared_columns(
                        new_df, df, shared, owner, source, advice
                )
                df = df.drop(columns=shared)
            new_df = new_df.merge(df, on=OBJECT.LABEL)
            owner.update({column: source for column in df.columns if column not in owner})

        return new_df

    @staticmethod
    def _refuse_conflicting_shared_columns(
            left: pd.DataFrame,
            right: pd.DataFrame,
            shared: List[Any],
            owner: Dict[Any, str],
            source: str,
            advice: Optional[Callable[[Tuple[str, ...]], str]],
    ) -> None:
        """Raise ``MeasurementConflictError`` if *left* and *right* disagree on *shared*.

        The two tables are aligned on ``Object_Label`` with an inner join, so
        only colonies both carry are compared. Values are compared as Python
        objects, which is exact for numbers and works for categoricals whose
        category sets differ (two grid shapes give exactly that, and pandas
        refuses ``==`` between such categoricals).
        """
        from phenotypic.sdk_.exceptions_ import MeasurementConflictError

        aligned = left[[OBJECT.LABEL, *shared]].merge(
                right[[OBJECT.LABEL, *shared]], on=OBJECT.LABEL
        )
        # merge() orders the result key, left columns, right columns, so the
        # two sides are addressed by position rather than by suffixed name.
        n_shared = len(shared)
        differs_any = np.zeros(len(aligned), dtype=bool)
        conflicting: List[Any] = []
        for position, column in enumerate(shared):
            left_values = aligned.iloc[:, 1 + position].astype(object).to_numpy()
            right_values = aligned.iloc[:, 1 + n_shared + position].astype(object).to_numpy()
            left_na = pd.isna(left_values)
            right_na = pd.isna(right_values)
            differs = left_na != right_na
            both = ~left_na & ~right_na
            differs[both] = left_values[both] != right_values[both]
            if differs.any():
                conflicting.append(column)
                differs_any |= differs
        if not conflicting:
            return

        columns = tuple(str(column) for column in conflicting)
        earlier = list(dict.fromkeys(owner[column] for column in conflicting))
        raise MeasurementConflictError(
                columns=columns,
                n_objects=int(differs_any.sum()),
                n_compared=len(aligned),
                sources=[*earlier, source],
                advice=(
                    advice(columns) if advice is not None else _GENERIC_CONFLICT_ADVICE
                ),
        )

    def _measurement_conflict_advice(
            self,
            image: Image,
            run_order: Dict[str, MeasureFeatures],
            columns: Tuple[str, ...],
    ) -> str:
        """The remedy for a ``measure()`` merge conflict on *columns*.

        Grid columns disagree when the image's grid and a grid finder the
        pipeline runs lay out different grids, so the remedy names both shapes
        and the default ``CenteredAutoGridFinder``. Any other column gets the
        generic remedy.
        """
        from phenotypic.abc_ import GridFinder
        from phenotypic.schema import GRID

        if not hasattr(image, "grid") or not any(
                GRID.owns_header(column) for column in columns
        ):
            return _GENERIC_CONFLICT_ADVICE
        grid_image = cast("GridImage", image)  # has a grid: duck-typed above

        image_grid = (
            f"The image is a GridImage whose {type(grid_image.grid_finder).__name__} "
            f"lays out {grid_image.nrows} rows x {grid_image.ncols} columns"
        )
        if not any(isinstance(step, GridFinder) for step in run_order.values()):
            return _GENERIC_CONFLICT_ADVICE
        explicit = [
            (key, step) for key, step in self._meas.items()
            if isinstance(step, GridFinder)
        ]
        if not explicit:  # the finder measure() added for the preset
            return (
                f"{image_grid}, but the pipeline's nrows={self._nrows}, "
                f"ncols={self._ncols} preset makes measure() add "
                f"CenteredAutoGridFinder(nrows={self._nrows}, "
                f"ncols={self._ncols}). Give the image and the pipeline the "
                f"same grid, the default CenteredAutoGridFinder with one "
                f"shape: set the pipeline's nrows/ncols to {grid_image.nrows} and "
                f"{grid_image.ncols}, or build the image with nrows={self._nrows}, "
                f"ncols={self._ncols}, or leave nrows and ncols off the "
                f"pipeline so measure() uses the image's own grid."
            )
        steps = ", ".join(
                f"'{key}' ({type(step).__name__})" for key, step in explicit
        )
        return (
            f"{image_grid}, but the pipeline's measurement step {steps} "
            f"assigns colonies to a grid of its own. Give the image and the "
            f"pipeline the same grid: use the default CenteredAutoGridFinder "
            f"with nrows={grid_image.nrows}, ncols={grid_image.ncols} in both, or remove "
            f"the grid finder from the pipeline's measurements so measure() "
            f"uses the image's own grid."
        )
