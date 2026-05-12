import os
import shutil
import random
from pathlib import Path
import kagglehub
import config

def setup_data(split_ratio=(0.8, 0.1, 0.1)):
    """
    Downloads dataset from Kaggle, maps folders to project classes,
    and performs a stratified split into train/val/test.
    """
    print("--- [Setup Data] Starting dataset preparation ---")
    
    # 1. Ensure dataset is downloaded
    print("[1/4] Checking Kaggle dataset...")
    raw_path = Path(kagglehub.dataset_download("tawsifurrahman/covid19-radiography-database"))
    
    # The actual images are inside a subfolder in some versions
    dataset_root = raw_path / "COVID-19_Radiography_Dataset"
    if not dataset_root.exists():
        dataset_root = raw_path
        
    print(f"      Source: {dataset_root}")

    # 2. Define Mapping (Kaggle folder -> Project class)
    mapping = {
        "COVID": "COVID-19",
        "Normal": "Normal",
        "Lung_Opacity": "Other",
        "Viral Pneumonia": "Pneumonia"
    }

    # 3. Process each class
    print("[2/4] Mapping and Splitting classes...")
    for src_folder, dst_class in mapping.items():
        if dst_class not in config.CLASS_NAMES:
            continue
            
        src_dir = dataset_root / src_folder
        if not src_dir.exists():
            print(f"      [WARNING] Source folder '{src_folder}' not found. Skipping.")
            continue

        # Check for nested 'images' folder (common in this dataset)
        images_subfolder = src_dir / "images"
        if images_subfolder.exists():
            src_dir = images_subfolder

        # Get all images
        images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        random.seed(config.SEED)
        random.shuffle(images)

        # Calculate split indices
        n = len(images)
        train_end = int(n * split_ratio[0])
        val_end = train_end + int(n * split_ratio[1])

        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:]
        }

        print(f"      - {dst_class:<10}: Total={n}, Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")

        # 4. Copy files
        for split_name, split_images in splits.items():
            dst_dir = config.BASE_DIR / "data" / split_name / dst_class
            dst_dir.mkdir(parents=True, exist_ok=True)
            
            # Limit to a reasonable number if needed for fast testing, 
            # but user wanted "completely", so we'll do all.
            for img_name in split_images:
                src_file = src_dir / img_name
                dst_file = dst_dir / img_name
                
                # Copying is safer than moving for cached datasets
                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)

    print("[3/4] Data organization complete.")
    print(f"[4/4] Project data directory: {config.DATA_DIR}")
    print("--- [Setup Data] Done ---")

if __name__ == "__main__":
    setup_data()
