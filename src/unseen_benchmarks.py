"""Held-out Strategy C benchmarks and CPU-only training-caption checks."""
import ast
from pathlib import Path
import re


UNSEEN_W8 = {
    "w8_gingerbread_frost": "gingerbread cookie village with white icing roofs, peppermint candy lanes, gumdrop hedges, and sugar-dusted porches, 16-bit SNES RPG top-down pixel art",
    "w8_mayan_jade_cenote": "ancient Mayan carved jade stepped temples with turquoise cenote pools, mossy limestone plazas, and golden sun totems, 16-bit SNES RPG top-down pixel art",
    "w8_victorian_fog_harbor": "Victorian brick harbor town with slate mansard warehouses, wet cobblestone piers, warm gaslight streetlamps, and foggy canal walkways, 16-bit SNES RPG top-down pixel art",
    "w8_celestial_starlight": "celestial midnight observatory citadel with indigo domed roofs, glowing silver starlight runes, astrolabe brass spires, and moonlit slate courtyards, 16-bit SNES RPG top-down pixel art",
    "w8_origami_paper_zen": "folded origami paper craft village with crisp white and coral geometric paper roofs, raked cream zen gravel lanes, and folded paper cranes, 16-bit SNES RPG top-down pixel art",
    "w8_biolum_fungus_cavern": "subterranean bioluminescent cavern town with glowing teal giant mushroom roofs, dark violet cavern stone paths, and luminescent spore ferns, 16-bit SNES RPG top-down pixel art",
}
UNSEEN_SINGLE_BANNED = "winter alpine igloo glacier blizzard ski egypt egyptian pyramid sphinx atlantis coral kelp mermaid"
UNSEEN_W8_BANNED = "gingerbread icing peppermint gumdrop cookie mayan cenote totem aztec victorian gaslight harbor pier canal mansard celestial observatory starlight astrolabe citadel rune origami crane zen bioluminescent luminescent cavern subterranean spore fungus"

_FILLER = {"16", "bit", "16-bit", "snes", "rpg", "top", "down", "top-down", "pixel", "art",
           "txm_ortho_rpg", "town", "village", "city", "with", "and", "the", "beside",
           "along", "around", "paths", "lanes", "roofs"}


def load_legacy_unseen():
    source = Path(__file__).resolve().parents[1] / "scripts/train_strategy_c_translator.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "UNSEEN"
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing UNSEEN benchmark in {source}")


def _grams(prompt):
    words = re.findall(r"[a-z0-9]+", prompt.lower().replace("txm_ortho_rpg", " "))
    content = [word for word in words if word not in _FILLER]
    return set(zip(content, content[1:], content[2:], content[3:]))


def _check_content(prompts):
    from scripts.generate_strategy_c_primitive_pairs import COMBINATIONS, pattern

    prompts = list(prompts)
    assert prompts, "Empty caption bank"
    held_out = [*load_legacy_unseen().values(), *UNSEEN_W8.values()]
    exact = {" ".join(p.casefold().split()) for p in held_out}
    grams = set().union(*map(_grams, held_out))
    banned = [pattern(words) for words in (UNSEEN_SINGLE_BANNED, UNSEEN_W8_BANNED)]
    pairs = [(key, pattern(a), pattern(b)) for key, (a, b) in COMBINATIONS.items()]
    for p in prompts:
        assert isinstance(p, str) and p.strip() and p.isascii() and p.isprintable(), repr(p)
        assert " ".join(p.casefold().split()) not in exact, f"Held-out caption: {p}"
        for regex in banned:
            match = regex.search(p)
            assert not match, (match.group(), p)
        for key, a, b in pairs:
            assert not (a.search(p) and b.search(p)), (key, p)
        shared = grams & _grams(p)
        assert not shared, (shared, p)


def audit_teacher_prompts(prompts):
    """SDXL descriptions include a fixed camera/style suffix beyond the caption budget."""
    _check_content(prompts)


def audit_wave8_prompts(prompts, check_existing_shards=True):
    prompts = list(prompts)
    _check_content(prompts)
    for p in prompts:
        assert len(p) <= 211, (len(p), p)
    if check_existing_shards:
        from scripts.generate_strategy_c_polish_pairs import check_leakage
        check_leakage(list(prompts))
