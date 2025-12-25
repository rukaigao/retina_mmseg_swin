from PIL import Image
import os

def tif_to_jpg_resize(
    tif_path,
    jpg_path,
    size=(5120, 5120),
    quality=95
):
    """
    Resize a .tif image to 1024x1024 and save as .jpg
    """
    # Open TIF safely
    with Image.open(tif_path) as img:
        # Convert to RGB if needed (JPEG does not support many TIFF modes)
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize with high-quality interpolation
        img = img.resize(size, resample=Image.BICUBIC)

        # Save as JPG
        img.save(
            jpg_path,
            format="JPEG",
            quality=quality,
            subsampling=0,   # keep maximum detail
            optimize=True
        )


if __name__ == "__main__":
    tif_path = "mmseg_retina_6cls/train/images/cohort_1_A_000000.tif"
    jpg_path = "output_5120.jpg"

    tif_to_jpg_resize(tif_path, jpg_path)
