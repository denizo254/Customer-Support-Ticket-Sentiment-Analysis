import spacy
from spacy.tokens import DocBin
import random

input_file = "train.spacy"  # set your file name here

# Load all docs
nlp = spacy.blank("en")
doc_bin = DocBin().from_disk(input_file)
docs = list(doc_bin.get_docs(nlp.vocab))

# Shuffle (optional, but usually good)
random.shuffle(docs)

# Split: 80% train, 20% dev
split = int(0.8 * len(docs))
train_docs = docs[:split]
dev_docs = docs[split:]

# Save outputs
DocBin(docs=train_docs).to_disk("train_split.spacy")
DocBin(docs=dev_docs).to_disk("dev_split.spacy")

print(f"✅ Split complete: {len(train_docs)} train, {len(dev_docs)} dev")