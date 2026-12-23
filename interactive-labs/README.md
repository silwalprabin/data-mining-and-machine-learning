# Interactive labs

[Course home](../README.md) · [Setup guide](../docs/setup-guide.md)

Seven playgrounds that run in your browser. Change a control and the model, its charts and its scores change with it. No programming is needed.

## Start the labs

After the [setup guide](../docs/setup-guide.md), run this from the top folder of the repository:

```bash
streamlit run interactive-labs/app.py
```

Your browser opens `http://localhost:8501`. Press `Ctrl+C` in the terminal to stop. To open a single lab, name its file instead:

```bash
streamlit run interactive-labs/clustering/app.py
```

**No Python on your computer?** Open [`labs_in_colab.ipynb`](labs_in_colab.ipynb) in Google Colab and run its two cells.

## The seven labs

| Lab | Weeks | What you can change | What you see |
|---|---|---|---|
| [Regression](regression/app.py) | 3 | Dataset, samples, noise, model, degree, learning rate, epochs, penalty | Fitted curve, actual and predicted values, cost curve, RMSE, MSE, MAE, R², all models compared |
| [Classification](classification/app.py) | 1, 2, 3, 5, 8 | Dataset, noise, scaling, two models side by side and their settings, threshold | Decision boundaries, confusion matrices, accuracy, precision, recall, F1, ROC curves |
| [Neural networks](neural-networks/app.py) | 4, 10 | Layers, neurons, activation, dropout, optimizer, learning rate, batch size, epochs | Network drawing, boundary, training and validation loss and accuracy, overfitting warning |
| [Clustering](clustering/app.py) | 6 | Dataset, algorithm, k, starting method, linkage, distance, epsilon, minimum samples | Clusters round by round, centroids and regions, silhouette, elbow curve, group profiles |
| [Association rules](association-rules/app.py) | 7 | Receipts, Apriori or FP-Growth, support, confidence, lift | Itemsets, rules, scatter of rules, product network, candidates counted |
| [Model evaluation](model-evaluation/app.py) | 8, 11 | Class balance, classifiers, threshold, costs, folds, measure | Confusion matrix, ROC and precision-recall curves, cost curve, cross-validation spread |
| [Dimensionality reduction](dimensionality-reduction/app.py) | 9 | Dataset, components, scaling, perplexity, seed, classifier | Explained variance, PCA and t-SNE maps, rebuilt digits, accuracy before and after |

## How to learn from a lab

1. **Predict.** Write down what you expect before you move a control.
2. **Change one thing.** Two changes at once cannot be told apart.
3. **Explain.** If the result surprised you, find out why before moving on.

Every lab opens with a **Things to try** box. Click a case and the lab fills in every control, runs the model and explains one idea in plain words:

- **Input, processing, output:** what goes in, what the algorithm does with it and what comes out.
- **Look at:** what to notice on the page, and why it happens.
- **Best practice:** what to do in a real project.
- **Now you change one thing:** one more step to try alone. Click the case again to put everything back.

Case 1 in every lab is the place to start. For class, each lab has its own [PowerPoint slides](../slides/README.md) with the steps.

## Limits

- Sample sizes, layers and epochs are capped so that the labs stay quick on an ordinary laptop.
- Datasets marked synthetic are invented for teaching. Their results are not facts about Nepal.
- The model evaluation lab lets you move the threshold on test data, which keeps it simple. In a real project, choose the threshold on validation data.

## For lecturers: put the labs on a public web address

The labs can be hosted for free on Streamlit Community Cloud, so students need only a link. It needs a Streamlit account linked to GitHub.

1. Create an app from this repository.
2. Set the main file to `interactive-labs/app.py`.
3. Deploy. The service reads [`interactive-labs/requirements.txt`](requirements.txt), which leaves out TensorFlow because no lab needs it.

This route has not been tested yet.

## For contributors

Each lab is one `app.py` file. Shared charts and data are in `src/dmml/labs.py`.

To add or change a case, edit the `CASES` list near the top of the lab. Each `labs.Case` has its texts and a `settings` dictionary. The names in `settings` are those in `DEFAULTS` just above it, and any control you leave out goes back to its default. If you add a control to a lab, give it a key (the lab's short name, an underscore and the control's name) and a line in `DEFAULTS`. The texts quote results, so run the case and check them after you change its settings.

The tests in `tests/test_labs.py` open every lab, move every control and fail if a control changes nothing.
