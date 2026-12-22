"""Connected, directed transaction neighborhood. No synthetic edges."""
from html import escape
from collections import deque
import networkx as nx
import plotly.graph_objects as go
from fingraph.network_report import step_edge_tables, network_edges
from analysis import DATA


def prepare_network(group):
    if group.empty or group["step"].nunique() != 1:
        raise ValueError("Mreža mora sadržavati transakcije iz jednog vremenskog koraka.")
    graph = nx.DiGraph()
    for row in group.itertuples():
        graph.add_node(("tx", int(row.tx_global)), txid=str(row.txId),
                       score=float(row.score), logit=float(row.logit))
    edges = network_edges(step_edge_tables(DATA, int(group["step"].iloc[0])),
                          group["tx_global"].tolist())
    for row in edges.itertuples():
        graph.add_edge((row.source_type, int(row.source_id)),
                       (row.destination_type, int(row.destination_id)))
    return graph


def focus_nodes(graph):
    return sorted((n for n in graph if n[0] == "tx"),
                  key=lambda n: (graph.degree(n) == 0,
                                 -graph.nodes[n]["logit"], n[1]))


def neighborhood(graph, root, tx_limit=20, addr_limit=12):
    """Expand only through real TX-TX edges or through shared addresses.
    An address is added together with a second transaction, not in isolation."""
    undirected = graph.to_undirected()
    included = {root}
    queue = deque([root])
    tx_count, addr_count = 1, 0
    while queue and tx_count < tx_limit:
        node = queue.popleft()
        paths = []
        for neighbor in undirected[node]:
            if neighbor[0] == "tx":
                paths.append((neighbor, None))
            else:
                paths.extend((target, neighbor) for target in undirected[neighbor]
                             if target[0] == "tx" and target != node)
        paths.sort(key=lambda p: (-graph.nodes[p[0]]["logit"], p[0][1],
                                  -1 if p[1] is None else p[1][1]))
        for target, via in paths:
            if target in included:
                continue
            if via is not None and via not in included:
                if addr_count >= addr_limit:
                    continue
                included.add(via)
                addr_count += 1
            included.add(target)
            queue.append(target)
            tx_count += 1
            if tx_count >= tx_limit:
                break
    return graph.subgraph(included).copy()


def draw_network(graph, root):
    view = neighborhood(graph, root)
    # Stable insertion order for reproducible layouts.
    stable = nx.DiGraph()
    stable.add_nodes_from((n, view.nodes[n]) for n in sorted(view))
    stable.add_edges_from(sorted(view.edges))
    view = stable
    pos = nx.spring_layout(view.to_undirected(), seed=42, k=1.3 / max(len(view), 2)**0.5,
                           iterations=180)
    fig = go.Figure()
    # Lines for every edge, arrowheads near destination. No inferred relations.
    xs, ys = [], []
    for a, b in view.edges:
        if a == b:
            continue
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        xs.extend([x0, x1, None])
        ys.extend([y0, y1, None])
        fig.add_annotation(x=x0 + (x1-x0)*0.76, y=y0 + (y1-y0)*0.76,
                           ax=x0+(x1-x0)*0.52, ay=y0+(y1-y0)*0.52,
                           xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, text="", arrowhead=2, arrowsize=0.8,
                           arrowwidth=1.1, arrowcolor="#91A4B0")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                            line=dict(color="#B7C8D0", width=1.2),
                            hoverinfo="skip", showlegend=False))
    for kind, title in [("tx", "Transakcija"), ("addr", "Zajednička adresa")]:
        nodes = [n for n in view if n[0] == kind]
        if not nodes:
            continue
        tx = kind == "tx"
        if tx:
            color = [view.nodes[n]["score"] for n in nodes]
            hover = [f"ID transakcije: {escape(view.nodes[n]['txid'])}<br>"
                     f"Interni ID: {n[1]}<br>Skor: {view.nodes[n]['score']:.4f}"
                     for n in nodes]
            marker = dict(size=[25 if n == root else 16 for n in nodes],
                          color=color, cmin=0, cmax=1,
                          colorscale=[[0,"#AADDD5"],[0.5,"#D9A345"],[1,"#BD4B42"]],
                          line=dict(color=["#193946" if n == root else "#FFFFFF" for n in nodes],
                                    width=[3 if n == root else 1.5 for n in nodes]),
                          colorbar=dict(title="Skor", thickness=11, len=0.62),
                          showscale=True)
        else:
            hover = [f"Interni ID adrese: {n[1]}" for n in nodes]
            marker = dict(size=12, symbol="diamond", color="#54778D",
                          line=dict(color="#FFFFFF", width=1))
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                                mode="markers", name=title, marker=marker,
                                hovertext=hover, hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_layout(template="plotly_white", height=480, margin=dict(l=12,r=12,t=20,b=10),
                      paper_bgcolor="#FFFFFF", plot_bgcolor="#F6F9FA",
                      dragmode="pan", hoverlabel=dict(bgcolor="#FFFFFF", font_color="#172D38"),
                      legend=dict(orientation="h", x=0, y=1.09),
                      xaxis=dict(visible=False, range=[-1.23,1.23]),
                      yaxis=dict(visible=False, range=[-1.23,1.23], scaleanchor="x"),
                      uirevision=str(root))
    return fig, sum(n[0]=="tx" for n in view), sum(n[0]=="addr" for n in view), view.number_of_edges()
