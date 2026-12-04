from rfdetr import RFDETRLarge


OUTPUT_DIR = "path/to/output/dir"
PRETRAINED_WEIGHTS = "path/to/pretrained/weights.pth"
BATCH_SIZE = 16


if __name__ == "__main__":
    model = RFDETRLarge(pretrained_weights=PRETRAINED_WEIGHTS)
    model.export(output_dir=OUTPUT_DIR, batch_size=BATCH_SIZE)