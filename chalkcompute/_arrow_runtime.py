"""Self-contained Arrow scalar codecs shared by the SDK and generated workers."""

import collections.abc as _chalk_cabc
import dataclasses as _chalk_dataclasses
import decimal as _chalk_decimal
import enum as _chalk_enum
import ipaddress as _chalk_ip
import uuid as _chalk_uuid
import types as _chalk_types
import typing as _chalk_typing


def _chalk_unwrap(annotation):
    if _chalk_typing.get_origin(annotation) is _chalk_typing.Annotated:
        return _chalk_unwrap(_chalk_typing.get_args(annotation)[0])
    if _chalk_typing.get_origin(annotation) in (
        _chalk_typing.Union,
        _chalk_types.UnionType,
    ):
        args = [
            arg for arg in _chalk_typing.get_args(annotation) if arg is not type(None)
        ]
        if len(args) == 1:
            return _chalk_unwrap(args[0])
    return annotation


def _chalk_has_contract(annotation):
    return isinstance(annotation, type) and hasattr(annotation, "__chalk_arrow_type__")


def _chalk_record_kind(annotation):
    if not isinstance(annotation, type) or _chalk_has_contract(annotation):
        return None
    if _chalk_dataclasses.is_dataclass(annotation):
        # These fields cannot be reconstructed by passing the stored values to __init__.
        init_code = getattr(annotation.__init__, "__code__", None)
        if (
            not annotation.__dataclass_params__.init
            or init_code is None
            or init_code.co_filename != "<string>"
            or hasattr(annotation, "__post_init__")
        ):
            return None
        fields = _chalk_dataclasses.fields(annotation)
        if any(not field.init for field in fields):
            return None
        if any(
            ty is _chalk_dataclasses.InitVar
            or isinstance(ty, _chalk_dataclasses.InitVar)
            for ty in _chalk_typing.get_type_hints(annotation).values()
        ):
            return None
        return "dataclass"
    model = next(
        (
            base
            for base in annotation.__mro__
            if base.__module__ in ("pydantic.main", "pydantic.v1.main")
            and base.__name__ == "BaseModel"
        ),
        None,
    )
    if model is not None:
        # Reconstructing a validated value must not run a user transformation a second time.
        if annotation.__init__ is not model.__init__ or getattr(
            annotation, "__pydantic_post_init__", None
        ):
            return None
        if getattr(annotation, "model_config", {}) or any(
            "Config" in base.__dict__
            for base in annotation.__mro__[: annotation.__mro__.index(model)]
        ):
            return None
        decorators = getattr(annotation, "__pydantic_decorators__", None)
        if decorators is not None and any(
            getattr(decorators, name, None)
            for name in (
                "validators",
                "field_validators",
                "root_validators",
                "model_validators",
                "field_serializers",
                "model_serializers",
                "computed_fields",
            )
        ):
            return None
        if any(
            getattr(annotation, name, None)
            for name in (
                "__validators__",
                "__pre_root_validators__",
                "__post_root_validators__",
            )
        ):
            return None
        fields = (
            annotation.model_fields
            if hasattr(annotation, "model_fields")
            else annotation.__fields__
        )
        # The Arrow struct uses field names. Alias paths can require a different input shape.
        if any(
            getattr(field, "metadata", None)
            or (getattr(field, "validation_alias", None) or field.alias or name) != name
            for name, field in fields.items()
        ):
            return None
        return "pydantic"
    return None


def _chalk_struct_fields(annotation):
    if not isinstance(annotation, type):
        return {}
    kind = _chalk_record_kind(annotation)
    if kind is not None:
        hints = _chalk_typing.get_type_hints(annotation, include_extras=True)
        if kind == "dataclass":
            return {
                field.name: hints[field.name]
                for field in _chalk_dataclasses.fields(annotation)
            }
        fields = (
            annotation.model_fields
            if hasattr(annotation, "model_fields")
            else annotation.__fields__
        )
        return {name: hints[name] for name in fields}
    if (
        _chalk_dataclasses.is_dataclass(annotation)
        or _chalk_typing.is_typeddict(annotation)
        or hasattr(annotation, "_fields")
        or hasattr(annotation, "__attrs_attrs__")
        or hasattr(annotation, "model_fields")
        or hasattr(annotation, "__fields__")
    ):
        return {
            name: value
            for name, value in _chalk_typing.get_type_hints(
                annotation, include_extras=True
            ).items()
            if not name.startswith("__")
        }
    return {}


def _chalk_can_rebuild_records(annotation, seen=()):
    annotation = _chalk_unwrap(annotation)
    if annotation in seen or _chalk_has_contract(annotation):
        return True
    origin = _chalk_typing.get_origin(annotation)
    if origin is not None:
        children = _chalk_typing.get_args(annotation)
    else:
        if (
            isinstance(annotation, type)
            and (
                _chalk_dataclasses.is_dataclass(annotation)
                or hasattr(annotation, "model_fields")
                or hasattr(annotation, "__fields__")
            )
            and _chalk_record_kind(annotation) is None
        ):
            return False
        children = _chalk_struct_fields(annotation).values()
    return all(
        _chalk_can_rebuild_records(child, (*seen, annotation)) for child in children
    )


def _chalk_needs_codec(annotation, *, schema_only=False, seen=(), records=None):
    annotation = _chalk_unwrap(annotation)
    origin = _chalk_typing.get_origin(annotation)
    if records is None:
        records = _chalk_can_rebuild_records(annotation)
    if origin in (tuple, set, frozenset) or (
        records and _chalk_record_kind(annotation) is not None
    ):
        return True
    if _chalk_has_contract(annotation):
        return not schema_only
    if annotation in seen:
        return False
    children = (
        _chalk_typing.get_args(annotation)
        if origin in (list, dict, _chalk_cabc.Mapping)
        else _chalk_struct_fields(annotation).values()
    )
    return any(
        _chalk_needs_codec(
            item, schema_only=schema_only, seen=(*seen, annotation), records=records
        )
        for item in children
    )


def _chalk_result_annotation(target):
    annotation = _chalk_typing.get_type_hints(target, include_extras=True).get("return")
    if _chalk_typing.get_origin(annotation) in (
        _chalk_cabc.Iterator,
        _chalk_cabc.Generator,
        _chalk_cabc.AsyncIterator,
        _chalk_cabc.AsyncGenerator,
    ):
        args = _chalk_typing.get_args(annotation)
        if args:
            return args[0]
    return annotation


def _chalk_pyarrow_type(annotation):
    # Custom values can supply their physical dtype in a standalone worker.
    import pyarrow as pa

    annotation = _chalk_unwrap(annotation)
    if _chalk_has_contract(annotation):
        factory = getattr(annotation, "__chalk_pyarrow_type__", None)
        return None if factory is None else factory()
    if _chalk_typing.get_origin(annotation) is list:
        (item,) = _chalk_typing.get_args(annotation)
        item_type = _chalk_pyarrow_type(item)
        if item_type is not None:
            return pa.large_list(
                pa.field(
                    "item",
                    item_type,
                    nullable=type(None) in _chalk_typing.get_args(item),
                )
            )
    return None


def _chalk_converter(annotation, *, encoding):
    """Convert one non-null value between its annotated and Arrow representations."""
    annotation = _chalk_unwrap(annotation)
    if _chalk_has_contract(annotation):
        return (
            annotation.__chalk_serialize__
            if encoding
            else annotation.__chalk_deserialize__
        )
    origin = _chalk_typing.get_origin(annotation)
    args = _chalk_typing.get_args(annotation)
    if origin is tuple and not (len(args) == 2 and args[1] is ...):
        items = [_chalk_nullable_converter(item, encoding=encoding) for item in args]

        def fixed_tuple(value):
            if encoding:
                if not isinstance(value, tuple) or len(value) != len(items):
                    raise TypeError(f"a fixed tuple of length {len(items)} is required")
                return {
                    str(i): convert(item)
                    for i, (convert, item) in enumerate(zip(items, value))
                }
            return tuple(convert(value[str(i)]) for i, convert in enumerate(items))

        return fixed_tuple
    if origin in (list, set, frozenset, tuple):
        convert = _chalk_nullable_converter(args[0], encoding=encoding)

        def sequence(value):
            if encoding:
                if not isinstance(value, origin):
                    raise TypeError(
                        f"a {origin.__name__} annotation requires a {origin.__name__} result"
                    )
                return [convert(item) for item in value]
            return origin(convert(item) for item in value.values)

        return sequence
    if origin in (dict, _chalk_cabc.Mapping):
        key = _chalk_nullable_converter(args[0], encoding=encoding)
        item = _chalk_nullable_converter(args[1], encoding=encoding)
        if encoding:
            return lambda value: [(key(k), item(v)) for k, v in value.items()]
        return lambda value: {key(pair[0]): item(pair[1]) for pair in value.values}
    fields = {
        name: _chalk_nullable_converter(child, encoding=encoding)
        for name, child in _chalk_struct_fields(annotation).items()
    }
    if (
        fields
        or _chalk_record_kind(annotation) is not None
        or _chalk_typing.is_typeddict(annotation)
    ):
        if encoding:
            return lambda value: {
                name: convert(
                    value[name] if isinstance(value, dict) else getattr(value, name)
                )
                for name, convert in fields.items()
            }
        return lambda value: annotation(
            **{name: convert(value[name]) for name, convert in fields.items()}
        )
    if isinstance(annotation, type) and issubclass(annotation, _chalk_enum.Enum):
        item_type = type(next(iter(annotation)).value)
        convert = _chalk_converter(item_type, encoding=encoding)
        if encoding:
            return lambda value: convert(value.value)
        return lambda scalar: annotation(convert(scalar))
    if annotation in (_chalk_decimal.Decimal, _chalk_uuid.UUID, _chalk_ip.IPv6Address):
        return str if encoding else lambda scalar: annotation(scalar.as_py())
    if annotation is _chalk_ip.IPv4Address:
        return int if encoding else lambda scalar: annotation(scalar.as_py())
    return (lambda value: value) if encoding else (lambda scalar: scalar.as_py())


def _chalk_nullable_converter(annotation, *, encoding):
    convert = _chalk_converter(annotation, encoding=encoding)
    if encoding:
        return lambda value: None if value is None else convert(value)
    return lambda scalar: convert(scalar) if scalar.is_valid else None


def _chalk_decoder(annotation, *, from_schema=False):
    if from_schema or _chalk_needs_codec(annotation):
        return _chalk_nullable_converter(annotation, encoding=False)
    return None


def _chalk_row_count(event, context):
    if context is not None and "input_num_rows" in context:
        return context["input_num_rows"]
    # Older worker images supply a plain dict. The SDK's marker carries its row count.
    if event:
        return len(next(iter(event.values())))
    raise ValueError(
        "Zero-column input requires a remote-call runtime that supplies input_num_rows."
    )


def _chalk_to_pylist(column):
    return column.to_pylist()


def _chalk_column_decoder(annotation):
    decoder = _chalk_decoder(annotation)
    if decoder is None:
        return _chalk_to_pylist
    return lambda column: [decoder(value) for value in column]


def _chalk_list_item(annotation):
    """The item annotation of a ``list[X]`` annotation, or ``None`` for anything else."""
    unwrapped = _chalk_unwrap(annotation)
    if _chalk_typing.get_origin(unwrapped) is list:
        args = _chalk_typing.get_args(unwrapped)
        return args[0] if args else object
    return None


def _chalk_annotation_list_depth(annotation):
    depth = 0
    item = _chalk_list_item(annotation)
    while item is not None:
        depth += 1
        item = _chalk_list_item(item)
    return depth


def _chalk_arrow_list_depth(arrow_type):
    import pyarrow as pa

    depth = 0
    while (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        depth += 1
        arrow_type = arrow_type.value_type
    if pa.types.is_null(arrow_type):
        # A column of only nulls or empty lists (``pa.array([None])``, ``pa.array([[]])``)
        # says nothing about how deeply the declared type nests.
        return None
    return depth


def _chalk_is_batch_event(event, input_types, reserved):
    """Whether a coalesced call's arguments are declared as batches of the column type.

    A parameter annotated ``list[X]`` over a column of ``X`` (``text: list[str]`` over a
    string column, ``vectors: list[list[float]]`` over a list<double> column) asks for the
    whole batch at once. An annotation nested as deeply as its column (``x: float`` over a
    double column, ``vector: list[float]`` over a list<double> column) is a per-row
    parameter, which is how functions without a batch signature have always been called.
    """
    styles = set()
    for name, column in event.items():
        if name in reserved:
            continue
        column_depth = _chalk_arrow_list_depth(column.type)
        if column_depth is None:
            # Uninformative column: keep the per-row behavior such a call always had.
            continue
        styles.add(_chalk_annotation_list_depth(input_types.get(name)) == column_depth + 1)
    if len(styles) > 1:
        raise ValueError(
            "A batched function must declare either every argument as a list of the "
            "column type (a whole-batch handler) or none of them; got a mix for "
            f"{sorted(name for name in event if name not in reserved)}"
        )
    return styles == {True}


def _chalk_batch_values(result, expected):
    """A whole-batch handler's return value as a list with one item per input row."""
    if hasattr(result, "to_pylist"):
        result = result.to_pylist()
    elif hasattr(result, "tolist"):
        result = result.tolist()
    elif isinstance(result, (str, bytes, dict)) or not hasattr(result, "__len__"):
        raise TypeError(
            "A batched function that takes list arguments must return a list with one "
            f"item per input row; got {type(result).__name__}"
        )
    else:
        result = list(result)
    if len(result) != expected:
        raise ValueError(
            "A batched function that takes list arguments must return one item per "
            f"input row: got {len(result)} for {expected} rows"
        )
    return result


def _chalk_batch_rows(values):
    """Values encoded as Arrow scalars become one array; plain values pass through."""
    import pyarrow as pa

    if values and isinstance(values[0], pa.Scalar):
        return pa.array([value.as_py() for value in values], type=values[0].type)
    return values


def _chalk_encoder(annotation, dtype=None, *, from_schema=False):
    if not from_schema and not _chalk_needs_codec(annotation):
        return None
    convert = _chalk_nullable_converter(annotation, encoding=True)

    def encode(value):
        import pyarrow as pa

        converted = convert(value)
        if isinstance(converted, pa.Scalar):
            return converted
        target = dtype if dtype is not None else _chalk_pyarrow_type(annotation)
        if (
            target is None
            and _chalk_typing.get_origin(_chalk_unwrap(annotation)) is list
            and converted
        ):
            target = pa.large_list(
                pa.field("item", pa.scalar(converted[0]).type, nullable=False)
            )
        if target is None and converted == []:
            raise TypeError(
                "empty lists of Arrow-backed values require the element class to define __chalk_pyarrow_type__"
            )
        return pa.scalar(converted, type=target)

    return encode
