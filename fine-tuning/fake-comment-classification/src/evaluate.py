import torch
from torch.utils.data import DataLoader
from src.config import BATCH_SIZE, TEST_PATH
from src.data_prep import load_data
from src.dataset import CommentDataset
from src.model import get_model


def evaluate():
    test_df = load_data(TEST_PATH)
    test_dataset = CommentDataset(test_df)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model().to(device)
    model.load_state_dict(torch.load("../experiments/roberta_base_upsampling/model.pt", map_location=device))
    model.eval()
    correct = 0
    total = 0
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    acc = correct / total
    print(f"Test Accuracy: {acc:.4f}")

if __name__ == "__main__":
    evaluate()
