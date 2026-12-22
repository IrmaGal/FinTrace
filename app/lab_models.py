
from pathlib import Path
from functools import lru_cache

import json

import numpy as np
import pandas as pd

from fingraph.subgraph_synthetic import (
    CLASSES,
    DIRECTED_FEATURES,
    UNDIRECTED_FEATURES,
    SIZE_PAIR,
    SYN_NN,
    make_dataset,
    featurize,
)

from fingraph.subgraph_features import (
    NODE_FEATURES,
    step_features,
)

from fingraph.subgraph_models import (
    NN_PARAMS,
    XGB_PARAMS,
    GraphData,
    make_sage,
    fit_standardizer,
    apply_standardizer,
)

from fingraph.subgraph_training import build_graph_store


MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "lab_models"
)

SEED = 42

XGB_MODELS = {
    "s1_directed": DIRECTED_FEATURES,
    "s1_undirected": UNDIRECTED_FEATURES,
}


def prepare_dataset(split):

    dataset = make_dataset(split)

    features, nodes, edges = featurize(dataset)

    store = build_graph_store(
        nodes,
        edges,
        features.network_id
    )

    return features, store


def prepare_graph_data(features, store, stats, device):

    graphs = []

    for group_id in features.network_id:

        X, src, dst = store[group_id]

        X = apply_standardizer(
            X,
            np.asarray(stats["node_mu"]),
            np.asarray(stats["node_sd"])
        ).astype(np.float32)

        graphs.append((X, src, dst))

    size_features = apply_standardizer(
        features[SIZE_PAIR].to_numpy(),
        np.asarray(stats["size_mu"]),
        np.asarray(stats["size_sd"])
    )

    return GraphData(
        graphs,
        size_features,
        device
    )


def sage_probabilities(model, data):

    import torch

    model.eval()

    probabilities = []

    with torch.no_grad():

        for start in range(0, data.n, 100):

            indices = np.arange(
                start,
                min(start + 100, data.n)
            )

            batch = data.batch(indices)

            logits = model(batch)

            probabilities.append(
                logits.softmax(dim=1).cpu().numpy()
            )

    return np.concatenate(probabilities, axis=0)


def train_models():

    import torch

    from xgboost import XGBClassifier

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path = MODEL_DIR / "manifest.json"

    manifest_path.unlink(missing_ok=True)

    torch.set_num_threads(2)

    torch.manual_seed(SEED)

    device = torch.device("cpu")

    rng = np.random.RandomState(SEED)

    print(
        "Generating synthetic datasets...",
        flush=True
    )

    datasets = {

        split: prepare_dataset(split)

        for split in ("train", "val", "test")

    }

    train, train_store = datasets["train"]

    val, val_store = datasets["val"]

    test, test_store = datasets["test"]

    print(f"Training graphs: {len(train)}")

    print(f"Validation graphs: {len(val)}")

    print(f"Test graphs: {len(test)}")

    y_train = train["y"].to_numpy()

    y_val = val["y"].to_numpy()

    y_test = test["y"].to_numpy()

    metrics = {}


    # XGBoost with and without direction-sensitive features

    for model_name, columns in XGB_MODELS.items():

        print(
            f"\nTraining {model_name}...",
            flush=True
        )

        params = {

            **XGB_PARAMS,

            "objective": "multi:softprob",

            "eval_metric": "mlogloss",

            "random_state": SEED,

        }

        model = XGBClassifier(**params)

        model.fit(
            train[columns].to_numpy(dtype=float),
            y_train
        )

        probabilities = model.predict_proba(
            test[columns].to_numpy(dtype=float)
        )

        predictions = probabilities.argmax(axis=1)

        accuracy = float(
            (predictions == y_test).mean()
        )

        metrics[model_name] = accuracy

        model.save_model(
            str(MODEL_DIR / f"{model_name}.json")
        )

        print(
            f"Test accuracy: {accuracy:.2%}",
            flush=True
        )


    # GraphSAGE feature preprocessing

    print(
        "\nPreparing GraphSAGE...",
        flush=True
    )

    node_data = np.concatenate([

        train_store[group_id][0]

        for group_id in train.network_id

    ])

    node_mu, node_sd = fit_standardizer(node_data)

    size_mu, size_sd = fit_standardizer(
        train[SIZE_PAIR].to_numpy()
    )

    stats = {

        "node_mu": node_mu.tolist(),

        "node_sd": node_sd.tolist(),

        "size_mu": size_mu.tolist(),

        "size_sd": size_sd.tolist()

    }

    train_data = prepare_graph_data(
        train,
        train_store,
        stats,
        device
    )

    val_data = prepare_graph_data(
        val,
        val_store,
        stats,
        device
    )

    test_data = prepare_graph_data(
        test,
        test_store,
        stats,
        device
    )


    # GraphSAGE training

    model = make_sage(

        d_node=len(NODE_FEATURES),

        hidden=NN_PARAMS["hidden"],

        dropout=NN_PARAMS["dropout"],

        n_out=len(CLASSES)

    ).to(device)

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=SYN_NN["lr"],

        weight_decay=SYN_NN["weight_decay"]

    )

    criterion = torch.nn.CrossEntropyLoss()

    y_tensor = torch.tensor(

        y_train,

        dtype=torch.long,

        device=device

    )

    best_accuracy = -1.0

    best_weights = None

    best_epoch = 0

    bad_epochs = 0

    batch_size = SYN_NN["batch"]

    print(
        "\nTraining S3 GraphSAGE...",
        flush=True
    )

    for epoch in range(
        1,
        SYN_NN["max_epochs"] + 1
    ):

        model.train()

        permutation = rng.permutation(
            train_data.n
        )

        losses = []

        for start in range(
            0,
            train_data.n,
            batch_size
        ):

            indices = permutation[
                start:start + batch_size
            ]

            batch = train_data.batch(indices)

            labels = y_tensor[
                torch.as_tensor(indices, device=device)
            ]

            optimizer.zero_grad()

            logits = model(batch)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            losses.append(loss.item())


        val_probabilities = sage_probabilities(
            model,
            val_data
        )

        val_predictions = val_probabilities.argmax(
            axis=1
        )

        val_accuracy = float(
            (val_predictions == y_val).mean()
        )

        if epoch == 1 or epoch % 5 == 0:

            print(

                f"Epoch {epoch:03d} | "

                f"Loss: {np.mean(losses):.4f} | "

                f"Validation accuracy: {val_accuracy:.2%}",

                flush=True

            )

        if val_accuracy > best_accuracy + 1e-9:

            best_accuracy = val_accuracy

            best_epoch = epoch

            best_weights = {

                key: value.detach().cpu().clone()

                for key, value in model.state_dict().items()

            }

            bad_epochs = 0

        else:

            bad_epochs += 1

            if bad_epochs >= SYN_NN["patience"]:

                print("Early stopping.")

                break


    model.load_state_dict(best_weights)

    test_probabilities = sage_probabilities(
        model,
        test_data
    )

    test_predictions = test_probabilities.argmax(
        axis=1
    )

    accuracy = float(
        (test_predictions == y_test).mean()
    )

    metrics["s3_graphsage"] = accuracy

    torch.save(

        best_weights,

        MODEL_DIR / "s3_graphsage.pt"

    )

    manifest = {

        "seed": SEED,

        "classes": list(CLASSES),

        "node_features": list(NODE_FEATURES),

        "size_features": list(SIZE_PAIR),

        "directed_features": list(DIRECTED_FEATURES),

        "undirected_features": list(UNDIRECTED_FEATURES),

        "hidden": NN_PARAMS["hidden"],

        "dropout": NN_PARAMS["dropout"],

        "best_epoch": best_epoch,

        "train_count": len(train),

        "validation_count": len(val),

        "test_count": len(test),

        "test_accuracy": metrics,

        "standardizer": stats

    }

    manifest_path.write_text(

        json.dumps(
            manifest,
            indent=4,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )

    print("\nTraining completed.")

    print(f"GraphSAGE best epoch: {best_epoch}")

    print("\nFinal test accuracy:")

    for name, value in metrics.items():

        print(f"{name}: {value:.2%}")

    print(f"\nModels saved in: {MODEL_DIR}")


@lru_cache(maxsize=1)
def load_models():

    import torch

    from xgboost import XGBClassifier

    torch.set_num_threads(2)

    manifest = json.loads(

        (MODEL_DIR / "manifest.json").read_text(
            encoding="utf-8"
        )

    )

    if (

        manifest["classes"] != list(CLASSES)

        or manifest["node_features"] != list(NODE_FEATURES)

        or manifest["size_features"] != list(SIZE_PAIR)

        or manifest["directed_features"] != list(DIRECTED_FEATURES)

        or manifest["undirected_features"] != list(UNDIRECTED_FEATURES)

    ):

        raise ValueError(
            "Konfiguracija modela ne odgovara trenutnom kodu."
        )

    models = {}

    for model_name in XGB_MODELS:

        model = XGBClassifier()

        model.load_model(

            str(MODEL_DIR / f"{model_name}.json")

        )

        models[model_name] = model

    sage = make_sage(

        d_node=len(NODE_FEATURES),

        hidden=manifest["hidden"],

        dropout=manifest["dropout"],

        n_out=len(CLASSES)

    )

    sage.load_state_dict(

        torch.load(

            MODEL_DIR / "s3_graphsage.pt",

            map_location="cpu",

            weights_only=True

        )

    )

    sage.eval()

    models["s3_graphsage"] = sage

    return models, manifest


def extract_graph_features(total, edges):

    tx = np.arange(
        total,
        dtype=np.int64
    )

    connections = np.asarray(

        edges,

        dtype=np.int64

    ).reshape(-1, 2).T

    empty_edges = np.empty(
        (2, 0),
        dtype=np.int64
    )

    members = pd.DataFrame({

        "network_id": ["lab"] * total,

        "step": 1,

        "tx_global": tx

    })

    features, nodes, link_table = step_features(

        tx,

        np.empty(0, dtype=np.int64),

        connections,

        empty_edges,

        empty_edges,

        members,

        1,

        np.empty(0, dtype=bool)

    )

    store = build_graph_store(

        nodes,

        link_table,

        features.network_id

    )

    return features, store


def format_prediction(name, probabilities, accuracy):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    best_index = int(
        probabilities.argmax()
    )

    return {

        "model": name,

        "prediction": CLASSES[best_index],

        "score": float(
            probabilities[best_index]
        ),

        "probabilities": {

            label: float(probabilities[i])

            for i, label in enumerate(CLASSES)

        },

        "test_accuracy": float(accuracy)

    }


def predict_graph(total, edges):

    if not (MODEL_DIR / "manifest.json").is_file():

        return []

    import torch

    models, manifest = load_models()

    features, store = extract_graph_features(
        total,
        edges
    )

    results = []


    # XGBoost predictions

    for model_name, columns in XGB_MODELS.items():

        probabilities = models[model_name].predict_proba(

            features[columns].to_numpy(dtype=float)

        )[0]

        results.append(

            format_prediction(

                model_name,

                probabilities,

                manifest["test_accuracy"][model_name]

            )

        )


    # GraphSAGE prediction

    graph_data = prepare_graph_data(

        features,

        store,

        manifest["standardizer"],

        torch.device("cpu")

    )

    probabilities = sage_probabilities(

        models["s3_graphsage"],

        graph_data

    )[0]

    results.append(

        format_prediction(

            "s3_graphsage",

            probabilities,

            manifest["test_accuracy"]["s3_graphsage"]

        )

    )

    return results


if __name__ == "__main__":

    train_models()
