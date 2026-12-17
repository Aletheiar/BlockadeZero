// Board packets passed to numpy. The four wall bits point N, E, S, W.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using U = uint8_t;
constexpr int D[] = {-15, 1, 15, -1};
constexpr int A = 21, F = 225 * 16;
struct Board {
    U w[225], p[2], t, ap, area[2];

    int flood(int start, U *dist) const {
        memset(dist, 255, 225);
        dist[start] = 0;
        int queue[225] = {start}, n = 1;
        for (int i = 0; i < n; ++i) {
            int s = queue[i];
            for (int d = 0; d < 4; ++d) {
                int j = s + D[d];
                if (!(w[s] & (1 << d)) && dist[j] == 255) {
                    dist[j] = dist[s] + 1;
                    queue[n++] = j;
                }
            }
        }
        return n;
    }
    // 0..3 move, 4..7 wall, 8..19 wall beyond an open adjacent edge,
    // 20 ends the turn. Return the numeric UI action, -1 for illegal.
    int action(int a) const {
        if (a == 20) return 675;
        int d = a < 8 ? a % 4 : (a - 8) / 3, s = p[t];
        if (w[s] & (1 << d)) return -1;
        if (a < 4) return s + D[d] == p[1-t] ? -1 : s + D[d];
        if (a >= 8) {
            s += D[d];
            d = (d + (a - 8) % 3 + 3) % 4;
            if (w[s] & (1 << d)) return -1;
        }
        return 225 + 2 * std::min(s, s + D[d]) + (d % 2 == 0);
    }
    void step(int m) {
        if (m < 225) p[t] = m;
        else if (m < 675) {
            int s = (m - 225) / 2, d = 1 + (m - 225) % 2;
            w[s] |= 1 << d;
            w[s + D[d]] |= 1 << (d ^ 2);
            U dist[225];
            int n = flood(p[0], dist);
            if (dist[p[1]] == 255) {
                area[0] = n;
                area[1] = flood(p[1], dist);
            }
        }
        if (--ap == 0 || m == 675) { ap = 5; t ^= 1; }
    }
    void encode(U *x) const {
        U a[225], b[225];
        flood(p[t], a);
        flood(p[1-t], b);
        for (int i = 0; i < 225; ++i, x += 16) {
            x[0] = 255 * (a[i] == 0);
            x[1] = 255 * (b[i] == 0);
            for (int j = 0; j < 4; ++j) x[2+j] = 255 * ((w[i] >> j) & 1);
            x[6] = 255 - std::min(255, 8 * a[i]);
            x[7] = 255 - std::min(255, 8 * b[i]);
            x[8] = a[i] < b[i] ? 255 : a[i] == b[i] ? 128 : 0;
            x[9] = 255 * (a[i] <= ap);
            x[10] = 255 * (b[i] <= 5);
            for (int j = 1; j <= 5; ++j) x[10+j] = 255 * (j == ap);
        }
    }
    // If our only open edge leads straight to the rival we cannot move.
    // Close all of their other exits before the shared edge to guarantee 1:1.
    int locked_draw() const {
        int here = p[t], rival = p[t^1];
        for (int d = 0; d < 4; ++d) {
            if (here + D[d] != rival || w[here] != (15 ^ (1 << d))) continue;
            int first = 4+d, cost = 1;
            for (int k = 0; k < 3; ++k) {
                int slot = 8+3*d+k;
                if (action(slot) >= 0) { first = slot; ++cost; }
            }
            return cost <= ap ? first : -1;
        }
        return -1;
    }
    // Contract all unbuildable edges, then test partitions of the small
    // remaining graph. Only accept a cut after a legal, ordered replay.
    int local_cut() const {
        const int a = p[t], b = p[t^1];
        int cells[225], group[225] = {}, count = 1;
        group[a] = 1;
        for (int d = 0; d < 4; ++d)
            if (!(w[a] & (1<<d))) group[a+D[d]] = 1 << count++;
        auto label = [&](int start) {
            int n = 1, tag = 1 << count++;
            cells[0] = start;
            group[start] = tag;
            for (int k = 0; k < n; ++k) {
                int u = cells[k];
                for (int d = 0; d < 4; ++d) if (!(w[u] & (1<<d))) {
                    int v = u+D[d];
                    if (!group[v]) { group[v] = tag; cells[n++] = v; }
                }
            }
            return n;
        };
        if (!group[b] && label(b) > 112) return -1;
        int slots[16], endpoints[16], n = 0;
        for (int i = 19; i >= 4; --i) {
            int m = action(i);
            if (m < 0) continue;
            int u = (m-225)/2, v = u + ((m-225)%2 ? 15 : 1);
            if (!group[u]) label(u);
            if (!group[v]) label(v);
            slots[n] = i;
            endpoints[n++] = group[u] | group[v];
        }
        // The middle cell is bit 0. Orthogonal adjacency gives at most
        // four neighboring cells and eight outer cells beyond them.
        for (int set = group[b]; set < (1<<count); set += 2) {
            if (!(set & group[b])) continue;
            int route[6], size = 0;
            for (int j = 0; j < n; ++j) {
                int part = set & endpoints[j];
                if (part && part != endpoints[j]) route[size++] = slots[j];
                if (size > ap) break;
            }
            if (!size || size > ap) continue;
            Board test = *this;
            for (int j = 0; j < size && !test.area[0]; ++j) {
                int m = test.action(route[j]);
                if (m < 0) break;
                test.step(m);
            }
            if (test.area[t] > test.area[t^1]) return route[0];
        }
        return -1;
    }
    int winning_cut(int previous) const {
        int q[225] = {p[t]}, first[225] = {-1}, n = 1;
        U depth[225] = {}, seen[225] = {};
        seen[p[t]] = 1;
        for (int i = 0; i < n; ++i) {
            Board test = *this;
            test.p[t] = q[i];
            test.ap -= depth[i];
            int cut = test.local_cut();
            if (cut >= 0) return i ? first[i] : cut;
            if (test.ap <= 1) continue;
            for (int d = 0; d < 4; ++d) if (!(w[q[i]] & (1<<d))) {
                int v = q[i]+D[d];
                if (v == p[t^1] || seen[v] || (!i && v == previous)) continue;
                seen[v] = 1;
                q[n] = v;
                first[n] = i ? first[i] : d;
                depth[n++] = depth[i]+1;
            }
        }
        return -1;
    }
    // Prove a win by approaching the opponent and closing its exits, the
    // shared edge last. Replay every wall and check the resulting area.
    int capture(int previous) const {
        int target = p[t^1], exits = 0;
        for (int d = 0; d < 4; ++d) exits += !(w[target] & (1 << d));
        int budget = ap - exits;
        if (budget < 0 || std::abs(p[t]/15-target/15) + std::abs(p[t]%15-target%15) > budget+1)
            return -1;
        int q[225] = {p[t]}, first[225] = {-1}, n = 1;
        U depth[225] = {}, seen[225] = {};
        seen[p[t]] = 1;
        for (int i = 0; i < n; ++i) {
            int s = q[i];
            for (int d = 0; d < 4; ++d) if (!(w[s] & (1 << d))) {
                int j = s + D[d];
                if (j == target) {
                    Board test = *this;
                    test.p[t] = s;
                    test.ap -= depth[i];
                    int a = first[i];
                    for (int k = 0; k < 3; ++k) {
                        int slot = 8 + d*3 + k, m = test.action(slot);
                        if (m < 0) continue;
                        if (a < 0) a = slot;
                        test.step(m);
                    }
                    test.step(test.action(4+d));
                    if (test.area[t] > test.area[t^1]) return a < 0 ? 4+d : a;
                } else if (depth[i] < budget && !seen[j] && (i || j != previous)) {
                    seen[j] = 1;
                    q[n] = j;
                    first[n] = i ? first[i] : d;
                    depth[n++] = depth[i]+1;
                }
            }
        }
        return -1;
    }
};
static_assert(sizeof(Board) == 231);
API void encode(int n, const Board *b, U *x, int *ids) {
    for (int i = 0; i < n; ++i) {
        b[i].encode(x + F*i);
        for (int a = 0; a < A; ++a) ids[A*i+a] = b[i].action(a);
    }
}
API int advance(int n, Board *boards, const int *moves, int *indices) {
    for (int i = 0; i < n; ++i) {
        auto &b = boards[i];
        int a = 0;
        while (a < A && b.action(a) != moves[i]) ++a;
        if (a == A || moves[i] < 0 || b.area[0]) return i;
        indices[i] = a;
        b.step(moves[i]);
    }
    return -1;
}

struct Edge {
    int move, child = -1, visits = 0;
    float prior, sum = 0;
};
struct Node {
    Edge edges[A];
    int visits = 0;
    float value;
    int win = -1;

    // A proved one-action win needs no further exploration at the root.
    void solve(const Board &b, int previous, bool last_action, float penalty) {
        win = b.locked_draw();
        if (win >= 0) return;
        win = b.capture(previous);
        if (win < 0 && b.ap > 1) win = b.winning_cut(previous);
        if (win >= 0) return;
        int best = -2;
        for (int i = 4; i < 20; ++i) if (edges[i].move >= 0) {
            Board next = b;
            next.step(edges[i].move);
            if (!next.area[0]) continue;
            int diff = next.area[b.t] - next.area[b.t^1];
            if (diff > 0) { win = i; break; }
            // With a mild cutoff cost the option of passing dominates a loss.
            int score = diff == 0 ? 0 : -1;
            if (last_action && score > best && score > -penalty) { win = i; best = score; }
        }
    }

    void expand(const Board &b, const float *logits, const float *noise, int previous) {
        float peak = -1e30f, total = 0, mass = 0;
        value = logits[A] - logits[A+1];
        for (int i = 0; i < A; ++i) {
            edges[i].move = b.action(i);
            // Walking straight back spends two AP for the same position.
            // Keep this pruning out of the rules and clear it after a wall or pass.
            if (i < 4 && edges[i].move == previous) edges[i].move = -1;
            if (edges[i].move >= 0) peak = std::max(peak, logits[i]);
        }
        for (int i = 0; i < A; ++i) if (edges[i].move >= 0) {
            total += edges[i].prior = std::exp(logits[i] - peak);
            if (noise) mass += noise[i];
        }
        for (int i = 0; i < A; ++i) if (edges[i].move >= 0) {
            edges[i].prior /= total;
            if (mass > 0) edges[i].prior = .75f*edges[i].prior + .25f*noise[i]/mass;
        }
    }
    Edge &select(float cpuct) {
        if (win >= 0) return edges[win];
        float scale = cpuct * std::sqrt(float(1 + visits++));
        float best = -1e30f;
        int action = 20;
        for (int i = 0; i < A; ++i) if (edges[i].move >= 0) {
            auto &e = edges[i];
            float q = e.visits ? e.sum/e.visits : value - .1f;
            float score = q + scale*e.prior/(1 + e.visits);
            if (score > best) { best = score; action = i; }
        }
        return edges[action];
    }
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<std::pair<Edge*, int>> path;
    Board root, leaf;
    int next, previous, turns, left;
    float penalty, draw_cost;
    bool solved;
    void descend(float cpuct) {
        path.clear();
        leaf = root;
        left = turns;
        next = 0;
        while (next >= 0) {
            auto &edge = nodes[next].select(cpuct);
            path.emplace_back(&edge, leaf.t);
            previous = edge.move < 225 && leaf.ap > 1 ? leaf.p[leaf.t] : -1;
            if (leaf.ap == 1 || edge.move == 675) --left;
            leaf.step(edge.move);
            next = edge.child;
        }
    }
    void backup(float value, float cost = 0) {
        // Each edge is valued from its actor's viewpoint, even mid-turn.
        for (auto &item : path) {
            item.first->sum += (item.second == leaf.t ? value : -value) - cost;
            ++item.first->visits;
        }
    }
};

API Tree *begin_search(int n, int sims, const Board *boards, const float *pred,
                       const float *noise, const int *previous, const int *remaining,
                       float penalty, float draw_cost) {
    auto trees = new Tree[n];
    for (int i = 0; i < n; ++i) {
        auto &tree = trees[i];
        tree.root = boards[i];
        tree.turns = remaining[i];
        tree.penalty = penalty;
        tree.draw_cost = draw_cost;
        tree.nodes.reserve(sims+1);
        tree.nodes.emplace_back().expand(tree.root, pred+i*(A+2), noise ? noise+i*A : nullptr,
                                         previous ? previous[i] : -1);
        tree.nodes.front().solve(tree.root, previous ? previous[i] : -1, tree.turns == 1 && tree.root.ap == 1, penalty);
    }
    return trees;
}
API int leaves(Tree *trees, int n, float cpuct, U *features, int *remaining) {
    #pragma omp parallel for num_threads(4) if(n >= 64)
    for (int i = 0; i < n; ++i) {
        auto &tree = trees[i];
        tree.descend(cpuct);
        auto &b = tree.leaf;
        tree.solved = true;
        if (b.area[0]) {
            int diff = b.area[b.t] - b.area[1-b.t];
            tree.backup((diff > 0) - (diff < 0), diff == 0 ? tree.draw_cost : 0);
        } else if (!tree.left) tree.backup(0, tree.penalty);
        else if (b.locked_draw() >= 0) tree.backup(0, tree.draw_cost);
        else if (b.capture(tree.previous) >= 0) tree.backup(1);
        else {
            tree.solved = false;
            b.encode(features + F * i);
        }
    }
    int count = 0;
    for (int i = 0; i < n; ++i) if (!trees[i].solved) {
        remaining[count] = trees[i].left;
        if (count != i) memcpy(features + F*count, features + F*i, F);
        ++count;
    }
    return count;
}
API void expand(Tree *trees, int n, const float *pred) {
    for (int i = 0; i < n; ++i) {
        auto &tree = trees[i];
        if (tree.solved) continue;
        tree.path.back().first->child = tree.nodes.size();
        tree.nodes.emplace_back().expand(tree.leaf, pred, nullptr, tree.previous);
        tree.backup(pred[A], pred[A+1]);
        pred += A+2;
    }
}
API void stats(Tree *trees, int n, float *visits, float *sums) {
    for (int i = 0; i < n; ++i) for (auto &e : trees[i].nodes[0].edges) {
        *visits++ = e.visits;
        *sums++ = e.sum;
    }
}
API void release(Tree *trees) { delete[] trees; }

#include "territory.inc"
