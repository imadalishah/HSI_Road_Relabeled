
datasetConfig = {
    # Original dataset RGB resolution images (3, 704x1280): *_rgb.tif
    "orig_RGB": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",
        "image_suffix": "_rgb.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/original",
        "mask_suffix": "_rgb.tif",
        "channels" : 3,
        "resolution": (704,1280),
        "out_classes": 2,
    },

    # Original dataset NIR resolution images (25, 192x384): *_nir.tif
    "orig_NIR": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",
        "image_suffix": "_nir.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/original",
        "mask_suffix": "_nir.tif",
        "channels" : 25,
        "resolution": (192,384),
        "out_classes": 2,
    },

    # Relabelled RGB, with original resolution images  (3, 704x1280): *_rgb.tif,
    "orig_relabel_RGB": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",
        "image_suffix": "_rgb.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/relabelledRGB/final",
        "mask_suffix": "_rgb.png",
        "channels" : 3,
        "resolution": (704,1280),
        "out_classes": 6,
    },

    # Relabelled-and-aligned RGB, with original resolution images  (3, 704x1280): *_rgb.tif,
    "align_relabel_RGB": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/aligned",
        "image_suffix": "_rgb.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/relabelledAligned/final",
        "mask_suffix": "_mask.png",
        "channels" : 3,
        "resolution": (192,384),
        "out_classes": 6,
    },

    # NIR with 6-class labels, using relabelle-and-aligned RGB masks
    "relabel_NIR": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",
        "image_suffix": "_nir.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/relabelledAligned/final",
        "mask_suffix": "_mask.png",
        "channels" : 25,
        "resolution": (192,384),
        "out_classes": 6,
    },

    # Fusion Orig NIR with Align RGB, using orig NIR Masks
    "Fusion_OrigClasses": {
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/aligned", # For align_RGB: 192x384
        "image_suffix": "_rgb.tif",
        "nir_path": "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",   # For orig NIR: 192x384
        "nir_suffix": "_nir.tif",
        "mask_path": "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/original",
        "mask_suffix": "_nir.tif",
        "rgb_channels": 3,
        "nir_channels": 25,
        "channels": 28,     # RGB(3) + NIR(25)
        "resolution": (192, 384),
        "out_classes": 2,
    },

    # Fusion Align & Relabelled RGB with NIR, using aligned_relabelled Masks
    "Fusion_Align_Rel": {
        # "path" : r"D:/Downloads_Backup/5. Datasets/HSI_Road/final_data/images/aligned",
        "image_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/aligned", # For align_RGB: 192x384
        "image_suffix": "_rgb.tif",
        "nir_path": "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/images/original",   # For orig NIR: 192x384
        "nir_suffix": "_nir.tif",
        "mask_path" : "/mnt/datasets/HyperSenseDatasets/Imad_Processed/HSI_Road_Relabelled/masks/relabelledAligned/final",
        "mask_suffix": "_mask.png",
        "rgb_channels": 3,
        "nir_channels": 25,
        "channels" : 28,     # RGB(3) + NIR(25)
        "resolution": (192,384),
        "out_classes": 6,
    },
}