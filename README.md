# data-mining-and-machine-learning
For Master's 3rd sem student at Islington

# Workshops: Deep Learning and Generative AI

| Week | Notebook | What you build | Open in Colab |
|---|---|---|---|
| 11 | [Deep Learning](W11_Deep_Learning.ipynb) | One neuron, a first deep network, a CNN, and a network with attention | [Launch](https://colab.research.google.com/github/silwalprabin/data-mining-and-machine-learning/blob/main/W11_Deep_Learning.ipynb) |
| 12 | [Generative AI: Transformer, LLM, RAG](W12_Generative_AI_Transformer_LLM_RAG.ipynb) | A tiny Transformer, then a RAG assistant that answers from your own documents | [Launch](https://colab.research.google.com/github/silwalprabin/data-mining-and-machine-learning/blob/main/W12_Generative_AI_Transformer_LLM_RAG.ipynb) |

Each one is a two-hour workshop with a team challenge, a quiz and notes for the teacher. Week 12 downloads about 1.1 GB of free models, so use Colab with a T4 GPU if you can.

# Running Interactive labs:
python3 -m venv .datamining-ml-workshop


Windows:       .datamining-ml-workshop\Scripts\Activate.ps1
Mac or Linux:  source .datamining-ml-workshop/bin/activate


python3 -m pip install -r interactive-labs/requirements.txt

streamlit run interactive-labs/app.py