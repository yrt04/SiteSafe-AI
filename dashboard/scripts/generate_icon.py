"""Generate high-contrast industrial app icons (icon.png and multi-size icon.ico) for SiteSafe AI."""

from pathlib import Path
from PIL import Image, ImageDraw

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ICO_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def generate_icons() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # Render at 4x supersampling (1024x1024) for anti-aliased LANCZOS downscaling
    size = 1024
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # 1. Dark slate rounded-square app tile (#0f172a) with subtle structural border (#1e293b)
    draw.rounded_rectangle(
        [32, 32, 992, 992],
        radius=220,
        fill=(15, 23, 42, 255),
        outline=(38, 54, 79, 255),
        width=16,
    )
    draw.rounded_rectangle(
        [56, 56, 968, 968],
        radius=198,
        fill=None,
        outline=(16, 185, 129, 55),
        width=6,
    )

    # 2. Geometric Emerald Safety Shield (#10b981 outer crest, #0b1120 recessed core)
    outer_shield = [
        (512, 142),
        (818, 252),
        (788, 578),
        (512, 882),
        (236, 578),
        (206, 252),
    ]
    inner_shield = [
        (512, 214),
        (748, 302),
        (724, 556),
        (512, 798),
        (300, 556),
        (276, 302),
    ]
    draw.polygon(outer_shield, fill=(16, 185, 129, 255))
    draw.polygon(inner_shield, fill=(11, 17, 32, 255))

    # 3. Amber Safety Visor / Hard-Hat Crown Chevron (#f59e0b) at top of shield core
    visor_chevron = [
        (356, 344),
        (512, 276),
        (668, 344),
        (644, 388),
        (512, 330),
        (380, 388),
    ]
    draw.polygon(visor_chevron, fill=(245, 158, 11, 255))

    # 4. Corner-bracket AI targeting reticle (#f59e0b) around central camera lens
    cx, cy = 512, 536
    half_box = 132
    arm = 44
    bw = 16
    amber = (245, 158, 11, 255)

    x1, y1, x2, y2 = cx - half_box, cy - half_box, cx + half_box, cy + half_box
    # Top-left bracket
    draw.rectangle([x1, y1, x1 + arm, y1 + bw], fill=amber)
    draw.rectangle([x1, y1, x1 + bw, y1 + arm], fill=amber)
    # Top-right bracket
    draw.rectangle([x2 - arm, y1, x2, y1 + bw], fill=amber)
    draw.rectangle([x2 - bw, y1, x2, y1 + arm], fill=amber)
    # Bottom-left bracket
    draw.rectangle([x1, y2 - bw, x1 + arm, y2], fill=amber)
    draw.rectangle([x1, y2 - arm, x1 + bw, y2], fill=amber)
    # Bottom-right bracket
    draw.rectangle([x2 - arm, y2 - bw, x2, y2], fill=amber)
    draw.rectangle([x2 - bw, y2 - arm, x2, y2], fill=amber)

    # 5. Central AI Camera Lens Emblem (emerald outer iris, dark aperture, specular glint)
    r_outer = 96
    r_mid = 66
    r_core = 34
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(16, 185, 129, 255))
    draw.ellipse([cx - r_mid, cy - r_mid, cx + r_mid, cy + r_mid], fill=(15, 23, 42, 255))
    draw.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(56, 189, 248, 255))
    # Optical lens highlight dot
    draw.ellipse([cx - 38, cy - 42, cx - 14, cy - 18], fill=(241, 245, 249, 235))

    icon_256 = canvas.resize((256, 256), Image.Resampling.LANCZOS)
    png_path = ASSETS_DIR / "icon.png"
    ico_path = ASSETS_DIR / "icon.ico"

    icon_256.save(png_path, format="PNG")
    canvas.save(ico_path, format="ICO", sizes=ICO_SIZES)
    print(f"[ICON] Saved {png_path} ({png_path.stat().st_size} bytes)")
    print(f"[ICON] Saved {ico_path} ({ico_path.stat().st_size} bytes, sizes={ICO_SIZES})")


if __name__ == "__main__":
    generate_icons()
