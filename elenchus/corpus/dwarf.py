"""Read ground truth from the DWARF debug info inside a MinGW-built PE.

The debug half of a compiled binary carries what the stripped half loses:
the real function names, their signatures, their types, the source line each
came from. This is the ground truth the whole project is measured against,
and the training pairs the encoder learns from - all of it for free, no
human labelling, because the compiler wrote it down.

Why extract the sections by hand. pyelftools reads DWARF well but expects an
ELF wrapper; a PE is not one. MinGW also stores long section names (.debug_info
is over eight characters) as a '/N' reference into the COFF string table
rather than inline, so the names have to be resolved before the sections can
be handed to pyelftools. Once resolved, pyelftools does the hard part -
walking the DIE tree, following type references, decoding forms.

Reading DWARF straight from the PE keeps ground truth independent of Ghidra,
whose own DWARF interpretation is unreliable here, and independent of the
container format: the same DIE-walking code would read an ELF's DWARF too,
which is where a future Linux corpus would begin.
"""

import io
from dataclasses import dataclass
from pathlib import PurePath
from struct import error as struct_error

import pefile
from elftools.common.exceptions import ELFError
from elftools.dwarf.dwarfinfo import (
    DebugSectionDescriptor,
    DwarfConfig,
    DWARFInfo,
)


@dataclass(frozen=True)
class GroundTruthFunction:
    """One function as the compiler recorded it, before stripping.

    address is the key that ties this back to the stripped binary: strip
    removes symbols, not code, so the entry point stays put.

    decl_file is the source file the compiler recorded. It is what separates
    the code we chose to compile from the runtime the toolchain linked in
    behind us, and that separation decides what may be trained on.
    """

    address: int
    name: str
    return_type: str
    param_types: tuple[str, ...]
    decl_file: str | None
    decl_line: int | None
    abi: dict | None = None

    @property
    def signature(self) -> str:
        params = list(self.param_types)
        if self.abi and self.abi.get("variadic"):
            params.append("...")
        return f"{self.return_type} {self.name}({', '.join(params)})"


def _resolve_section_names(pe, raw):
    """Return {resolved_name: bytes} for every section.

    A section named '/N' points at offset N in the COFF string table, which
    sits right after the symbol table. Short names are taken as-is.
    """
    strtab_off = (
        pe.FILE_HEADER.PointerToSymbolTable
        + pe.FILE_HEADER.NumberOfSymbols * 18
    )

    def resolve(name_field):
        name = name_field.rstrip(b"\x00").decode("utf-8", "replace")
        if name.startswith("/"):
            pos = strtab_off + int(name[1:])
            end = raw.index(b"\x00", pos)
            return raw[pos:end].decode("utf-8", "replace")
        return name

    return {resolve(s.Name): s.get_data() for s in pe.sections}


def _dwarf_from_pe(path):
    """Build a DWARFInfo from the debug sections of a PE, or return None.

    None means the binary carries no .debug_info - it was built without -g,
    or already stripped. That is a fact about the binary, not an error.
    """
    with open(path, "rb") as f:
        raw = f.read()

    try:
        pe = pefile.PE(path, fast_load=True)
    except pefile.PEFormatError:
        # Not a PE at all - a source file, an ELF, a text blob. No ground
        # truth to read, and that is a fact about the input, not an error.
        return None

    sections = _resolve_section_names(pe, raw)

    if not sections.get(".debug_info"):
        return None

    def desc(name):
        blob = sections.get(name, b"")
        if not blob:
            return None
        return DebugSectionDescriptor(io.BytesIO(blob), name, 0, len(blob), 0)

    return DWARFInfo(
        config=DwarfConfig(
            little_endian=True, default_address_size=8, machine_arch="x86-64"
        ),
        debug_info_sec=desc(".debug_info"),
        debug_aranges_sec=desc(".debug_aranges"),
        debug_abbrev_sec=desc(".debug_abbrev"),
        debug_frame_sec=desc(".debug_frame"),
        eh_frame_sec=None,
        debug_str_sec=desc(".debug_str"),
        debug_loc_sec=None,
        debug_ranges_sec=None,
        debug_line_sec=desc(".debug_line"),
        debug_addr_sec=desc(".debug_addr"),
        debug_str_offsets_sec=desc(".debug_str_offsets"),
        debug_line_str_sec=desc(".debug_line_str"),
        debug_pubtypes_sec=None,
        debug_pubnames_sec=None,
        debug_sup_sec=None,
        gnu_debugaltlink_sec=None,
        debug_loclists_sec=desc(".debug_loclists"),
        debug_rnglists_sec=desc(".debug_rnglists"),
        debug_types_sec=None,
    )


# Everything that can go wrong reading malformed debug information. ELFError
# belongs here and was missing: pyelftools raises from its own exception tree,
# not from Python's builtins, so a catch list of standard types looks
# thorough and silently lets ELFParseError through. One such error, in one
# compilation unit of one binary, ended a corpus run that had been going for
# hours.
DWARF_ERRORS = (ELFError, AssertionError, KeyError, ValueError, AttributeError,
                IndexError, struct_error)


def _decode(value):
    """Return a str for a DWARF string attribute, whatever form it took."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _file_table(dwarf, cu):
    """Return {index: path} for the source files this unit was built from.

    DW_AT_decl_file is an index, not a name: the compiler writes the file
    list once per unit and refers to it by number. Resolving it is what makes
    provenance possible - telling a function we compiled from one the
    toolchain brought along, without keeping a list of runtime function names
    that would rot with the next MinGW release.

    The indexing base moved in DWARF 5: file 0 became the unit's own primary
    source, where DWARF 4 started counting at 1. Both are handled because the
    corpus may be rebuilt with a different GCC.

    A unit with no line program yields an empty table; the caller then leaves
    decl_file unset rather than guessing.

    A relative name filed under directory 0 is anchored at the unit's own
    source directory, not at the compilation directory. The corpus compiles
    every source by its path (data/corpus/<package>/...), so its files carry
    their directory and headers come through -I; the only relative names left
    under directory 0 are ones a #line directive spelled without a directory.
    duktape's amalgamation has 145 of them ("duk_api_stack.c"), and resolving
    them against the compilation directory put every duktape function in the
    root of whichever checkout built it - an identity that changed from
    machine to machine. Left bare they would be worse: two packages each with
    a #line "utf8.c" would look like one file shared between packages, and
    the dataset drops those. Anchored, such a name lives in its package. The
    path names where the directive points, not a file that exists on disk.

    A name that carries a directory is anchored too, at the ancestor the
    generator ran in; see _anchored. That covers bison and flex output, which
    names its source relative to the package root rather than to the unit.
    """
    try:
        program = dwarf.line_program_for_CU(cu)
    except DWARF_ERRORS:
        return {}

    if program is None:
        return {}

    anchor = _unit_directory(cu)
    header = program.header
    version = header.get("version", 4)
    directories = [_decode(d) for d in header.get("include_directory", [])]
    entries = header.get("file_entry", [])

    table = {}
    for position, entry in enumerate(entries):
        name = _decode(entry.name)
        index = position if version >= 5 else position + 1

        directory = None
        dir_index = getattr(entry, "dir_index", None)
        if dir_index is not None:
            if version >= 5:
                if 0 <= dir_index < len(directories):
                    directory = directories[dir_index]
            elif 1 <= dir_index <= len(directories):
                directory = directories[dir_index - 1]

        anchored = None
        if not _is_absolute(name):
            if directory is not None and not _is_absolute(directory):
                anchored = _anchored(anchor, f"{directory}/{name}")
            elif dir_index == 0:
                anchored = _anchored(anchor, name)

        if anchored:
            table[index] = anchored
        elif directory and not _is_absolute(name):
            table[index] = f"{directory}/{name}"
        else:
            table[index] = name

    return table


def _anchored(anchor, name):
    """Where a relative name filed under directory 0 points, or None.

    A bare name belongs to the unit's own directory, as duktape's #line names
    do. A name that carries a directory was written by a generator that ran
    somewhere above the unit - bison and flex spell yara's lexers
    "libyara/lexer.c", relative to the package root they ran in, not to
    libyara/ where the unit sits. GCC files those under a relative directory
    entry of their own ("libyara"), so the caller hands the two back joined.
    Resolved against the compilation directory they land in the root of
    whichever checkout built them, the same machine-dependent identity bare
    duktape names once had.

    The generator's directory is found by walking up from the unit: the
    deepest ancestor whose name is the first component of the relative name.
    Nothing in this corpus is compiled by a name relative to the build
    directory - every source is passed as data/corpus/<package>/... - so a
    relative name under directory 0 can only be a directive's. When no
    ancestor matches, or the match is the path's first component and leaves
    no directory to anchor at, the caller keeps its old resolution rather
    than invent one.
    """
    if not anchor:
        return None

    name = name.replace("\\", "/")
    head, slash, _rest = name.partition("/")
    if not slash:
        return f"{anchor}/{name}"

    parts = anchor.split("/")
    for depth in range(len(parts), 0, -1):
        if parts[depth - 1] != head:
            continue
        base = "/".join(parts[:depth - 1])
        return f"{base}/{name}" if base else None

    return None


def _is_absolute(name):
    return name.startswith(("/", "\\")) or ":" in name[:3]


def _unit_directory(cu):
    """The directory of the unit's own source file, or None if it has none."""
    if cu is None:
        return None
    try:
        attribute = cu.get_top_DIE().attributes.get("DW_AT_name")
    except DWARF_ERRORS:
        return None
    if attribute is None:
        return None
    source = _decode(attribute.value).replace("\\", "/")
    directory, _slash, _file = source.rpartition("/")
    return directory or None


def _die_name(die):
    attr = die.attributes.get("DW_AT_name")
    if attr is None:
        return None
    return _decode(attr.value)


def _type_name(die, offsets, depth=0):
    """Turn a type DIE into a readable C type, following references.

    depth guards against a cyclic or pathological type graph rather than
    trusting the debug info to be well-formed.
    """
    if die is None:
        return "void"
    if depth > 16:
        return "?"

    tag = die.tag

    def inner():
        ref = die.attributes.get("DW_AT_type")
        if ref is None:
            return None
        return offsets.get(ref.value + die.cu.cu_offset)

    if tag in ("DW_TAG_base_type", "DW_TAG_typedef"):
        return _die_name(die) or "?"
    if tag == "DW_TAG_pointer_type":
        return _type_name(inner(), offsets, depth + 1) + "*"
    if tag in ("DW_TAG_const_type", "DW_TAG_volatile_type"):
        # A qualifier on a pointer belongs after the star, where C writes it:
        # const char *const * is a pointer to a constant pointer to constant
        # characters. Put in front of both, it read "const const char**".
        word = "const" if tag == "DW_TAG_const_type" else "volatile"
        target = inner()
        name = _type_name(target, offsets, depth + 1)
        if target is not None and target.tag == "DW_TAG_pointer_type":
            return f"{name} {word}"
        return f"{word} {name}"
    if tag == "DW_TAG_structure_type":
        return "struct " + (_die_name(die) or "anon")
    if tag == "DW_TAG_union_type":
        return "union " + (_die_name(die) or "anon")
    if tag == "DW_TAG_enumeration_type":
        return "enum " + (_die_name(die) or "anon")
    if tag == "DW_TAG_array_type":
        return _type_name(inner(), offsets, depth + 1) + "[]"

    name = _die_name(die)
    return name if name else tag.replace("DW_TAG_", "")


# DW_ATE_* base-type encodings (DWARF 5, section 7.8).
_ENCODINGS = {
    0x02: ("int", False),       # boolean
    0x04: ("float", None),
    0x05: ("int", True),        # signed
    0x06: ("int", True),        # signed char
    0x07: ("int", False),       # unsigned
    0x08: ("int", False),       # unsigned char
    0x10: ("int", False),       # UTF (char16_t, char32_t)
}

_QUALIFIERS = ("DW_TAG_typedef", "DW_TAG_const_type", "DW_TAG_volatile_type",
               "DW_TAG_restrict_type", "DW_TAG_atomic_type")


def _abi_type(die, offsets, depth=0):
    """Resolve a type DIE to what a calling convention needs to know.

    A type's name says nothing about its width: uint32_t, u32 and word are
    all four unsigned bytes, and only the chain of typedefs down to a base
    type says so. The verifier passes arguments and reads return values by
    this, so it is resolved here, from the debug information, rather than
    guessed later from names.

    Returns {"kind", "size", "signed"}; kind is one of int, float, pointer,
    struct, union, function, complex, void or unknown.
    """
    def result(kind, size=0, signed=None):
        return {"kind": kind, "size": size, "signed": signed}

    if die is None:
        return result("void")
    if depth > 16:
        return result("unknown")

    def inner():
        ref = die.attributes.get("DW_AT_type")
        if ref is None:
            return None
        return offsets.get(ref.value + die.cu.cu_offset)

    def size():
        attr = die.attributes.get("DW_AT_byte_size")
        return attr.value if attr is not None else 0

    tag = die.tag
    if tag in _QUALIFIERS:
        return _abi_type(inner(), offsets, depth + 1)
    if tag == "DW_TAG_base_type":
        encoding = die.attributes.get("DW_AT_encoding")
        if encoding is not None and encoding.value == 0x03:
            return result("complex", size())
        kind, signed = _ENCODINGS.get(encoding.value if encoding else None,
                                      ("unknown", None))
        return result(kind, size(), signed)
    if tag in ("DW_TAG_pointer_type", "DW_TAG_reference_type",
               "DW_TAG_rvalue_reference_type"):
        return result("pointer", size() or 8, False)
    if tag == "DW_TAG_array_type":
        # A parameter declared as an array is a pointer to its first element.
        return result("pointer", 8, False)
    if tag == "DW_TAG_enumeration_type":
        underlying = inner()
        if underlying is not None:
            return _abi_type(underlying, offsets, depth + 1)
        return result("int", size(), None)
    if tag == "DW_TAG_structure_type":
        return result("struct", size())
    if tag == "DW_TAG_union_type":
        return result("union", size())
    if tag == "DW_TAG_subroutine_type":
        return result("function")
    return result("unknown")


def ground_truth(path, unit=None):
    """Yield a GroundTruthFunction for every defined function with an address.

    Compilation units that pyelftools cannot parse - a malformed header, an
    empty unit from the CRT - are skipped rather than aborting the whole file.
    A binary is a mix of the code we compiled and runtime glue; the glue is
    allowed to be messy.

    unit, if given, is the file name of the one compilation unit to read;
    every other unit is passed over after reading only its first entry. A
    claim's DLL holds one unit of ours and sixteen of MinGW's startup code,
    and reading them all was the largest single cost of V0-E.
    """
    dwarf = _dwarf_from_pe(path)
    if dwarf is None:
        return

    cu_iter = dwarf.iter_CUs()
    while True:
        try:
            cu = next(cu_iter)
        except StopIteration:
            break
        except DWARF_ERRORS:
            # One unit was malformed. The iterator cannot recover its
            # position, so we stop - the units we care about come first.
            break

        if unit is not None:
            try:
                name = _die_name(cu.get_top_DIE())
            except DWARF_ERRORS:
                continue
            if name is None or PurePath(name.replace("\\", "/")).name != unit:
                continue

        try:
            dies = list(cu.iter_DIEs())
        except DWARF_ERRORS:
            if unit is not None:
                break
            continue

        offsets = {die.offset: die for die in dies}
        file_table = _file_table(dwarf, cu)

        for die in dies:
            if die.tag != "DW_TAG_subprogram":
                continue

            # pyelftools decodes attributes lazily, so a malformed form only
            # raises here, on the one function that carries it. Losing that
            # function is acceptable; losing the unit around it is not.
            try:
                function = _subprogram(die, offsets, file_table, cu.cu_offset,
                                       dwarf, cu)
            except DWARF_ERRORS:
                continue

            if function is not None:
                yield function

        if unit is not None:
            # The unit asked for is read; a build has one of that name, and
            # every unit after it is the runtime's. Reading on only parsed
            # their headers and abbreviations, a third of V0-E's time.
            return


def _range_entry(dwarf, cu, die):
    """The entry address of a function given as address ranges, or None.

    From -O2 GCC can move a function's unlikely paths into a separate
    .cold part; its subprogram then has DW_AT_ranges - the hot part first,
    the cold part after - and no DW_AT_low_pc. The function is entered at
    the start of its first range (checked against the symbol table of such
    a build: the first range starts at the function's symbol, the second at
    its .cold symbol). Missed before, such functions were left out of the
    ground truth: 111 of V0-E's 6995 (docs/equivalence.md, EQ2).
    """
    attr = die.attributes.get("DW_AT_ranges")
    if attr is None or dwarf is None:
        return None
    try:
        lists = dwarf.range_lists()
        if lists is None:
            return None
        top = cu.get_top_DIE().attributes.get("DW_AT_low_pc")
        base = top.value if top else 0
        for entry in lists.get_range_list_at_offset(attr.value, cu=cu):
            if hasattr(entry, "base_address"):         # a base address entry
                base = entry.base_address
                continue
            if entry.begin_offset == entry.end_offset:  # an empty range
                continue
            return (entry.begin_offset if getattr(entry, "is_absolute", False)
                    else base + entry.begin_offset)
    except DWARF_ERRORS:
        return None
    return None


def _subprogram(die, offsets, file_table, cu_offset, dwarf=None, cu=None):
    """Build a GroundTruthFunction from one subprogram DIE, or None."""
    name = _die_name(die)
    low = die.attributes.get("DW_AT_low_pc")
    address = low.value if low is not None else _range_entry(dwarf, cu, die)
    if name is None or address is None:
        return None

    ret_ref = die.attributes.get("DW_AT_type")
    ret_die = offsets.get(ret_ref.value + cu_offset) if ret_ref else None

    params = []
    resolved = []
    variadic = False
    for child in die.iter_children():
        if child.tag == "DW_TAG_unspecified_parameters":
            # The "..." of a variadic function. Without this the function
            # looks as if it took only its named parameters.
            variadic = True
            continue
        if child.tag != "DW_TAG_formal_parameter":
            continue
        p_ref = child.attributes.get("DW_AT_type")
        p_die = offsets.get(p_ref.value + cu_offset) if p_ref else None
        params.append(_type_name(p_die, offsets))
        resolved.append(_abi_type(p_die, offsets))

    line_attr = die.attributes.get("DW_AT_decl_line")
    file_attr = die.attributes.get("DW_AT_decl_file")

    return GroundTruthFunction(
        address=address,
        name=name,
        return_type=_type_name(ret_die, offsets),
        param_types=tuple(params),
        decl_file=file_table.get(file_attr.value) if file_attr else None,
        decl_line=line_attr.value if line_attr else None,
        abi={"return": _abi_type(ret_die, offsets), "params": resolved,
             "variadic": variadic},
    )


@dataclass(frozen=True)
class GlobalVariable:
    """A variable at file scope with a fixed address, as the compiler laid it.

    plain is whether we know which of its bytes are values: an integer, a
    float, a pointer, an enumeration, an array of those - every byte - or a
    structure of such members, whose padding, bytes no member owns, two
    correct builds may leave different (EQ9). A union, a bit-field, or a
    structure too large to list is not plain.

    element is a scalar's or a scalar array's element size, every byte a
    value. leaves, for a structure or an array of them, are its values as
    (offset, size), padding left out; empty for the uniform case.
    """

    name: str
    address: int
    size: int
    plain: bool
    element: int = 0
    leaves: tuple = ()


_DW_OP_ADDR = 0x03

# A structure listed value by value is compared value by value; past this
# many, it is left unshared rather than carried around as a huge list.
MAX_LEAVES = 4096


def _leaves_of(layout):
    """A layout's values as (offset, size), for laying it inside another."""
    size, plain, element, leaves = layout
    if leaves:
        return leaves
    return tuple((i, element) for i in range(0, size, element))


def _variable_layout(die, offsets, depth=0):
    """(size, plain, element size, leaves) of a variable's type, or None if
    its size is unknown. See GlobalVariable."""
    if die is None or depth > 16:
        return None

    def inner(of=die):
        ref = of.attributes.get("DW_AT_type")
        if ref is None:
            return None
        return offsets.get(ref.value + of.cu.cu_offset)

    def byte_size():
        attr = die.attributes.get("DW_AT_byte_size")
        return attr.value if attr is not None else None

    tag = die.tag
    if tag in _QUALIFIERS:
        return _variable_layout(inner(), offsets, depth + 1)
    if tag in ("DW_TAG_base_type", "DW_TAG_pointer_type",
               "DW_TAG_enumeration_type"):
        size = byte_size() or (8 if tag == "DW_TAG_pointer_type" else None)
        return (size, True, size, ()) if size else None
    if tag == "DW_TAG_union_type":
        size = byte_size()
        return (size, False, 0, ()) if size else None
    if tag == "DW_TAG_structure_type":
        size = byte_size()
        if not size:
            return None
        leaves = []
        for member in die.iter_children():
            if member.tag != "DW_TAG_member":
                continue
            attrs = member.attributes
            location = attrs.get("DW_AT_data_member_location")
            if ("DW_AT_bit_size" in attrs or "DW_AT_data_bit_offset" in attrs
                    or location is None or not isinstance(location.value, int)):
                return (size, False, 0, ())
            layout = _variable_layout(inner(member), offsets, depth + 1)
            if layout is None or not layout[1] or not layout[0]:
                return (size, False, 0, ())
            count = len(layout[3]) or layout[0] // layout[2]
            if len(leaves) + count > MAX_LEAVES:
                return (size, False, 0, ())
            leaves.extend((location.value + o, n) for o, n in _leaves_of(layout))
        if not leaves or len(leaves) > MAX_LEAVES:
            return (size, False, 0, ())
        return (size, True, 0, tuple(leaves))
    if tag == "DW_TAG_array_type":
        element = _variable_layout(inner(), offsets, depth + 1)
        if element is None:
            return None
        count = 1
        subranges = [c for c in die.iter_children()
                     if c.tag == "DW_TAG_subrange_type"]
        if not subranges:
            return None
        for subrange in subranges:
            if "DW_AT_count" in subrange.attributes:
                count *= subrange.attributes["DW_AT_count"].value
            elif "DW_AT_upper_bound" in subrange.attributes:
                bound = subrange.attributes["DW_AT_upper_bound"].value
                if not isinstance(bound, int):
                    return None          # a variable-length bound
                count *= bound + 1
            else:
                return None              # `extern int a[];`: no size
        if not count:
            return None
        size, plain, width, leaves = element
        if not leaves:
            return (size * count, plain, width, ())
        if not plain or len(leaves) * count > MAX_LEAVES:
            return (size * count, False, 0, ())
        return (size * count, True, 0, tuple(
            (i * size + o, n) for i in range(count) for o, n in leaves))
    return None


def global_variables(path, unit=None) -> dict:
    """The file-scope variables of a binary's own units, by name.

    Only those with a fixed address (a DW_OP_addr location) and a known size
    are returned; a declaration without a definition has neither. unit, as
    for ground_truth, limits the reading to one compilation unit.
    """
    dwarf = _dwarf_from_pe(path)
    if dwarf is None:
        return {}
    found = {}
    cu_iter = dwarf.iter_CUs()
    while True:
        try:
            cu = next(cu_iter)
        except StopIteration:
            break
        except DWARF_ERRORS:
            break                        # as in ground_truth: ours come first
        try:
            top = cu.get_top_DIE()
            name = _die_name(top)
            if unit is not None and (name is None or PurePath(
                    name.replace("\\", "/")).name != unit):
                continue
            dies = list(cu.iter_DIEs())
        except DWARF_ERRORS:
            continue
        offsets = {die.offset: die for die in dies}
        for die in top.iter_children():
            if die.tag != "DW_TAG_variable":
                continue
            try:
                variable = _global_variable(die, offsets)
            except DWARF_ERRORS:
                continue
            if variable is not None and variable.name not in found:
                found[variable.name] = variable
        if unit is not None:
            break                        # as in ground_truth: the one unit
    return found


def _global_variable(die, offsets):
    location = die.attributes.get("DW_AT_location")
    if location is None or not isinstance(location.value, list):
        return None
    expr = location.value
    # DW_OP_addr and an address as wide as the unit's: 8 bytes on x86-64,
    # 4 on 32-bit x86.
    width = die.cu["address_size"]
    if len(expr) != 1 + width or expr[0] != _DW_OP_ADDR:
        return None
    address = int.from_bytes(bytes(expr[1:1 + width]), "little")
    name = _die_name(die)
    if name is None and "DW_AT_specification" in die.attributes:
        spec = offsets.get(die.attributes["DW_AT_specification"].value
                           + die.cu.cu_offset)
        name = _die_name(spec) if spec is not None else None
        type_die = spec
    else:
        type_die = die
    if name is None:
        return None
    ref = type_die.attributes.get("DW_AT_type") if type_die is not None else None
    if ref is None:
        return None
    layout = _variable_layout(offsets.get(ref.value + die.cu.cu_offset), offsets)
    if layout is None:
        return None
    return GlobalVariable(name, address, *layout)
