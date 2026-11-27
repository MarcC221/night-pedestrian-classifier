"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import torch
from PIL import Image


def save_image(pixels, path):
    """Save a (H, W, 3) or (H, W) tensor of numbers 0..255 as a JPEG file."""
    pixels = pixels.clamp(0, 255).to(torch.uint8).numpy()
    Image.fromarray(pixels).convert("RGB").save(path, quality=95)


def make_fake_llvip(root, scenes=6, frames=8, width=320, height=256):
    """Create the folders and files under root. Returns root."""
    torch.manual_seed(0)
    for folder in ["Annotations", "visible/train", "visible/test", "infrared/train", "infrared/test"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    for scene in range(1, scenes + 1):
        folder = "train" if scene <= scenes - 2 else "test"
        for frame in range(1, frames + 1):
            name = f"{scene:02d}{frame:04d}"
            visible = torch.randint(0, 40, (height, width, 3))
            thermal = 60 + 30 * torch.linspace(0, 1, height)[:, None] + 6 * torch.randn(height, width)
            objects = ""
            for _ in range(torch.randint(1, 4, (1,)).item()):
                h = torch.randint(40, 90, (1,)).item()
                w = int(h * 0.4)
                x1 = torch.randint(0, width - w, (1,)).item()
                y1 = torch.randint(height // 3, height - h, (1,)).item()
                thermal[y1:y1 + h, x1:x1 + w] = 210
                visible[y1:y1 + h, x1:x1 + w] += 25
                objects += (f"  <object><name>person</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
                            f"<xmax>{x1 + w}</xmax><ymax>{y1 + h}</ymax></bndbox></object>\n")
            x = torch.randint(20, width - 60, (1,)).item()
            y = torch.randint(20, height - 40, (1,)).item()
            thermal[y:y + 25, x:x + 50] = 215
            save_image(visible, root / "visible" / folder / f"{name}.jpg")
            save_image(thermal, root / "infrared" / folder / f"{name}.jpg")
            xml = (f"<annotation>\n  <filename>{name}.jpg</filename>\n"
                   f"  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>\n"
                   f"{objects}</annotation>\n")
            with open(root / "Annotations" / f"{name}.xml", "w", encoding="utf-8") as fp:
                fp.write(xml)
    return root
