from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

"""
a simple wrapper class for the transformers library
to handle tokenization and embedding generation for a given model

"""
class TransformerModel: 
    def __init__(self, model_name: str):
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name).to(self.device)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)


    def tokenize_text(self, text: str):
        return self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    def generate_embeddings(self, text: str):
        inputs = self.tokenize_text(text)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state
    