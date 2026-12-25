"""Links between similar countries, and breadth-first search. Used by notebook 03 and by the dashboard."""
from collections import deque


def make_links(names, distance, n=3):
    """Link every country to its n most similar countries. Links work in both directions."""
    links = {name: {} for name in names}
    for i, a in enumerate(names):
        closest = sorted((j for j in range(len(names)) if j != i), key=lambda j: distance[i][j])[:n]
        for j in closest:
            links[a][names[j]] = links[names[j]][a] = float(distance[i][j])
    return {a: sorted(b, key=b.get) for a, b in links.items()}          # most similar first


def bfs(links, start, is_goal=lambda country: False):
    """Breadth-first search. Returns (path to the first goal or None, steps to every country reached)."""
    queue, steps, came_from = deque([start]), {start: 0}, {start: None}
    while queue:
        country = queue.popleft()                    # oldest first: all 1-step countries before any 2-step country
        if is_goal(country):
            path = []
            while country is not None:               # walk back to the start
                path.append(country)
                country = came_from[country]
            return path[::-1], steps
        for other in links[country]:
            if other not in steps:
                steps[other] = steps[country] + 1
                came_from[other] = country
                queue.append(other)
    return None, steps
