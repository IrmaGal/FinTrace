
from graphlib import TopologicalSorter

import numpy as np

from fingraph.subgraph_synthetic import (
    CLASSES,
    make_group
)

from lab_models import predict_graph


def generate_graph(pattern, size, noise, seed):

    if pattern not in CLASSES:

        raise ValueError(
            "Nepoznat strukturni obrazac."
        )

    if size not in range(6, 13):

        raise ValueError(
            "Broj transakcija mora biti između 6 i 12."
        )

    if noise not in (0.0, 0.3, 0.6):

        raise ValueError(
            "Nepoznat nivo šuma."
        )

    if not 0 <= seed < 2**32:

        raise ValueError(
            "Neispravan seed."
        )

    rng = np.random.RandomState(seed)

    edges, total = make_group(

        rng,

        pattern,

        size,

        noise,

        drop=0.0 if noise == 0 else 0.1,

        extra=0.0 if noise == 0 else 0.1

    )

    parents = {
        i: set() for i in range(total)
    }

    outgoing = {
        i: 0 for i in range(total)
    }

    for u, v in edges:

        parents[v].add(u)

        outgoing[u] += 1

    levels = {}

    for i in TopologicalSorter(
        parents
    ).static_order():

        levels[i] = 1 + max(

            (levels[p] for p in parents[i]),

            default=-1

        )

    columns = {}

    for i in range(total):

        columns.setdefault(
            levels[i],
            []
        ).append(i)

    width = max(

        760,

        len(columns) * 76 + 100

    )

    height = max(

        380,

        max(map(len, columns.values())) * 38 + 70

    )

    nodes = []

    for column, group in sorted(columns.items()):

        for row, i in enumerate(group):

            if len(columns) > 1:

                x = 55 + column * (

                    width - 110

                ) / (len(columns) - 1)

            else:

                x = width / 2

            y = (row + 1) * height / (

                len(group) + 1

            )

            nodes.append({

                "id": i,

                "x": round(x, 2),

                "y": round(y, 2),

                "original": i < size,

                "in_degree": len(parents[i]),

                "out_degree": outgoing[i]

            })


    predictions = []

    prediction_error = None

    try:

        predictions = predict_graph(
            total,
            edges
        )

    except Exception as exc:

        prediction_error = str(exc)


    return {

        "pattern": pattern,

        "seed": seed,

        "nodes": nodes,

        "edges": [
            list(edge) for edge in edges
        ],

        "width": width,

        "height": height,

        "total": total,

        "base": size,

        "extra": total - size,

        "predictions": predictions,

        "prediction_error": prediction_error

    }
