"""Static font instances for Typst, cut from the installed variable fonts.

Typst 0.14 renders a variable font at its default weight only, so bold text
in Plus Jakarta Sans (the diagrams) or Fira Code (the code) would come out
regular. ``StaticFonts`` pins the ``wght`` axis at each weight the theme uses
and renames each instance so that Typst sees one family ("Plus Jakarta Sans",
"Fira Code") with the right weights and styles. The text font, Libertinus
Serif, is built into Typst and needs no instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

USER_FONTS = Path.home() / "Library" / "Fonts"

WEIGHT_NAMES = {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}

# OS/2 fsSelection bits.
FS_ITALIC = 1 << 0
FS_BOLD = 1 << 5
FS_REGULAR = 1 << 6
FS_USE_TYPO_METRICS = 1 << 7

# macStyle bits in the head table.
MAC_BOLD = 1 << 0
MAC_ITALIC = 1 << 1


@dataclass(frozen=True)
class FontInstance:
    """One static font to cut from a variable font.

    Attributes:
        source: The variable font file name inside the user's font folder.
        family: The family name Typst should see.
        weight: The ``wght`` axis value and OS/2 weight class.
        italic: Whether the instance is the italic style.
    """

    source: str
    family: str
    weight: int
    italic: bool = False

    @property
    def style_name(self) -> str:
        """The subfamily name, for example ``"SemiBold Italic"``."""
        base = WEIGHT_NAMES[self.weight]
        if not self.italic:
            return base
        return "Italic" if base == "Regular" else f"{base} Italic"

    @property
    def postscript_name(self) -> str:
        """The PostScript name, for example ``"FiraCode-Bold"``."""
        return f"{self.family.replace(' ', '')}-{self.style_name.replace(' ', '')}"

    @property
    def file_name(self) -> str:
        """The output file name, for example ``"FiraCode-Bold.ttf"``."""
        return f"{self.postscript_name}.ttf"


def _family_instances(source: str, family: str, weights: tuple[int, ...],
                      italic: bool = False) -> tuple[FontInstance, ...]:
    return tuple(FontInstance(source, family, w, italic) for w in weights)


DEFAULT_INSTANCES: tuple[FontInstance, ...] = (
    _family_instances("PlusJakartaSans[wght].ttf", "Plus Jakarta Sans", (400, 500, 600, 700))
    + _family_instances("PlusJakartaSans-Italic[wght].ttf", "Plus Jakarta Sans", (400, 700), italic=True)
    + _family_instances("FiraCode-VF.ttf", "Fira Code", (400, 700))
)


class StaticFonts:
    """Creates the static font instances the theme needs, once.

    Args:
        target: Folder that receives the static ``.ttf`` files.
        source_dir: Folder that holds the variable fonts.
        instances: The instances to create.
    """

    def __init__(self, target: Path, source_dir: Path = USER_FONTS,
                 instances: tuple[FontInstance, ...] = DEFAULT_INSTANCES) -> None:
        self._target = target
        self._source_dir = source_dir
        self._instances = instances

    def ensure(self) -> tuple[Path, ...]:
        """Create every missing instance; existing files are kept as a cache.

        Returns:
            The paths of all instance files, created or cached.

        Raises:
            FileNotFoundError: If a variable font is not installed.
            ImportError: If fontTools is not available to this interpreter.
        """
        self._target.mkdir(parents=True, exist_ok=True)
        missing = tuple(i for i in self._instances if not (self._target / i.file_name).exists())
        for instance in missing:
            self._create(instance)
        if missing:
            print(f"[fonts] created {len(missing)} static instance(s) in {self._target}")
        else:
            print(f"[fonts] using cached instances in {self._target}")
        return tuple(self._target / i.file_name for i in self._instances)

    def _create(self, instance: FontInstance) -> None:
        source = self._source_dir / instance.source
        if not source.exists():
            raise FileNotFoundError(
                f"Font {source} is not installed. Install Plus Jakarta Sans and "
                "Fira Code (Google Fonts) into ~/Library/Fonts, then build again.")
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont

        variable = TTFont(source)
        static = instantiateVariableFont(variable, {"wght": instance.weight})
        renamed = _rename(static, instance)
        renamed.save(self._target / instance.file_name)

    @property
    def folder(self) -> Path:
        """The folder to pass to ``typst --font-path``."""
        return self._target


def _rename(font, instance: FontInstance):
    """Give a freshly cut instance its family, style and weight metadata.

    The font object was just created by the instancer and is owned here, so
    it is updated in place before being saved.

    Args:
        font: The static ``TTFont`` returned by the instancer.
        instance: The instance description.

    Returns:
        The same font object, renamed.
    """
    full_name = f"{instance.family} {instance.style_name}"
    names = {
        1: instance.family if instance.weight in (400, 700) else f"{instance.family} {WEIGHT_NAMES[instance.weight]}",
        2: _ribbi_style(instance),
        3: f"{instance.postscript_name};static",
        4: full_name,
        6: instance.postscript_name,
        16: instance.family,
        17: instance.style_name,
    }
    name_table = font["name"]
    for name_id in (1, 2, 3, 4, 6, 16, 17, 25):
        name_table.removeNames(nameID=name_id)
    for name_id, value in names.items():
        name_table.setName(value, name_id, 3, 1, 0x409)
        name_table.setName(value, name_id, 1, 0, 0)
    _set_style_bits(font, instance)
    return font


def _ribbi_style(instance: FontInstance) -> str:
    bold = instance.weight == 700
    if instance.italic:
        return "Bold Italic" if bold else "Italic"
    return "Bold" if bold else "Regular"


def _set_style_bits(font, instance: FontInstance) -> None:
    os2 = font["OS/2"]
    os2.usWeightClass = instance.weight
    bold = instance.weight == 700
    selection = os2.fsSelection & FS_USE_TYPO_METRICS
    selection |= FS_ITALIC if instance.italic else 0
    selection |= FS_BOLD if bold else 0
    selection |= FS_REGULAR if not (bold or instance.italic) else 0
    os2.fsSelection = selection
    font["head"].macStyle = (MAC_BOLD if bold else 0) | (MAC_ITALIC if instance.italic else 0)
