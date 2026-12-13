#include <map>
#include <set>
#include <unordered_map>
#include <vector>
#include <queue>
#include <algorithm>
#include <list>
#include <cassert>
#include <stdexcept>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

struct TrieNode {
    std::unordered_map<int, TrieNode*> children;
    TrieNode* fail = nullptr;
    TrieNode* parent = nullptr;
    int token = -1; // 会被赋值为真实的token id
    int freq = 0;
    int depth = 0;

    void clear() {
        parent = nullptr;
        fail = nullptr;
        children.clear();
        token = -1;
        freq = 0;
        depth = 0;
    }
};

struct DraftBuffer {
    std::vector<int> tree_candidates;   // draft tree按照BFS顺序记录token id，一维
    std::vector<int> position_ids;

    std::vector<std::vector<int>> candidates;   // 记录draft tree中的真实token id，每一行是一个candidate，从root到leaf的路径
    std::vector<std::vector<int>> attn_mask;
    std::vector<std::vector<int>> retrieve_indices; // 和candidates对应，从记录token id改为记录在树中的下标（宽度优先）
    int ac_selected_count = 0;  // selected.size()，和tokenbin_budget相加等于64
    int tokenbin_budget = 0;
    int tokenbin_candidate_count = 0;   // TokenBin 实际返回的候选路径条数
    bool fallback_used = false;
};

class TokenBin {
private:
    std::vector<std::vector<int>> adj_matrix;
    int top_k;

    struct Node {
        int token;
        int pos_parent;
        int breadth;
        int depth;

        Node(int token, int pos_parent, int breadth, int depth)
        : token(token), pos_parent(pos_parent), breadth(breadth), depth(depth) {

        }
    };

public:
    TokenBin(int vocab_size, int top_k) : top_k(top_k) {
        adj_matrix.resize(vocab_size);
        for (auto& adj_vec : adj_matrix) {
            adj_vec.resize(top_k);
        }
        adj_matrix.shrink_to_fit();
    }

    void update(const std::vector<int>& input_ids, const std::vector<std::vector<int>>& adj_vectors) {
        for (size_t i = 0; i < input_ids.size(); ++i) {
            int token_id = input_ids[i];

            if (token_id >= adj_matrix.size()) {
                continue;
            }

            adj_matrix[token_id] = adj_vectors[i];
        }
    }

    std::vector<std::vector<int>> retrieve(int next_token, int max_num_draft, bool is_chain = false) {  // max_num_draft就是tokenbin_budget
        if (next_token >= adj_matrix.size()) {
            return {{next_token}};
        }

        std::vector<std::vector<int>> candidates;

        std::vector<Node> q;

        q.emplace_back(next_token, -1, is_chain ? 1 : top_k, 0);    // 初始化根节点，(start_token, pos_parent, breath, depth)
        max_num_draft--;    // start token也算在max_num_draft里

        size_t head = 0;

        while (head < q.size()) {
            auto u = q[head++];

            int pos_u = head - 1;
            int breadth = u.breadth, depth = u.depth, token = u.token;

            if (max_num_draft > 0 && breadth > 0 && token < adj_matrix.size()) {
                int next_breadth = depth == 1 ? breadth : (breadth >> 1);
                int next_depth = depth + 1;
                for (int i = 0; i < breadth && max_num_draft > 0; i++) {
                    int child = adj_matrix[token][i];
                    q.emplace_back(child, pos_u, std::max(1, next_breadth), next_depth);    // 先构造新节点，再插入
                    next_breadth >>= 1;
                    max_num_draft--;
                }
            } else { // Leaf node
                std::vector<int> candidate;

                while (pos_u >= 0) {    // 回溯找到根节点
                    candidate.push_back(q[pos_u].token);
                    pos_u = q[pos_u].pos_parent;
                }

                // leaf to root -> root to leaf
                candidates.emplace_back(candidate.rbegin(), candidate.rend());
            }
        }

        return candidates;
    }
};

class Trie {
protected:
    TrieNode* root = nullptr;
    std::vector<TrieNode> nodes;
    std::list<TrieNode*> lru_list;
    std::unordered_map<TrieNode*, std::list<TrieNode*>::iterator> lru_map;
    TrieNode* _cur_state;
    int _node_count;

    int node_id(TrieNode* node) const {
        if (node == nullptr) {
            return -1;
        }
        return static_cast<int>(node - nodes.data());
    }

    TrieNode* node_from_id(int id) {
        if (id < 0) {
            return root;
        }
        if (id >= static_cast<int>(nodes.size())) {
            return nullptr;
        }
        TrieNode* node = &nodes[id];
        if (node != root && node->token == -1) {
            return nullptr;
        }
        return node;
    }

    std::vector<int> path_to_node(TrieNode* node) const {
        std::vector<int> path;
        while (node != nullptr && node != root) {
            path.push_back(node->token);
            node = node->parent;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    int lru_rank(TrieNode* target) const {
        int rank = 0;
        for (auto node : lru_list) {
            if (node == target) {
                return rank;
            }
            rank++;
        }
        return -1;
    }

    void append_int_vector_json(std::ostringstream& out, const std::vector<int>& values) const {
        out << "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << values[i];
        }
        out << "]";
    }

    void append_node_json(std::ostringstream& out, TrieNode* node) const {
        out << "{";
        out << "\"id\":" << node_id(node);
        out << ",\"token\":" << node->token;
        out << ",\"freq\":" << node->freq;
        out << ",\"depth\":" << node->depth;
        out << ",\"children_count\":" << node->children.size();
        out << ",\"parent\":" << node_id(node->parent);
        out << ",\"fail\":" << node_id(node->fail);
        out << ",\"lru_rank\":" << lru_rank(node);
        out << ",\"path\":";
        append_int_vector_json(out, path_to_node(node));
        out << "}";
    }

    std::vector<TrieNode*> reachable_nodes() const {
        std::vector<TrieNode*> result;
        std::queue<TrieNode*> q;
        q.push(root);
        while (!q.empty()) {
            TrieNode* node = q.front();
            q.pop();
            result.push_back(node);
            for (const auto& [_, child] : node->children) {
                q.push(child);
            }
        }
        return result;
    }

    void touch(TrieNode* node) {
        auto it = lru_map.find(node);
        assert(it != lru_map.end());
        lru_list.splice(lru_list.begin(), lru_list, it->second);
        lru_map[node] = lru_list.begin();
    }

    void touch_prefix(TrieNode* node) {
        while (node) {
            if (root == nullptr) {
                node->fail = node; // Root's fail points to itself
            } else {
                node->fail = root; // All other nodes' fail points to root initially
            }
            auto it = lru_map.find(node);
            assert(it != lru_map.end());
            lru_list.splice(lru_list.begin(), lru_list, it->second);
            lru_map[node] = lru_list.begin();
            node = node->parent;
        }
    }

    TrieNode* get_new_node() {
        // Ensure the last node in the LRU list is empty
        assert(lru_list.back()->children.empty());
        TrieNode* node = lru_list.back();
        if (node->parent) {
            auto it = node->parent->children.find(node->token);
            if (it != node->parent->children.end() && it->second == node) {
                node->parent->children.erase(it); // Remove this node from parent's children
            }
        }
        node->clear();
        if (root == nullptr) {
            node->fail = node; // Root's fail points to itself
        } else {
            node->fail = root; // All other nodes' fail points to root initially
        }
        touch(node);
        _node_count++;
        return node;
    }

public:
    Trie(int max_nodes) : nodes(max_nodes) {
        max_nodes = std::max(max_nodes, 1);
        _node_count = 0;
        for (auto& node : nodes) {
            node.clear();
            lru_list.push_back(&node);
            lru_map[&node] = prev(lru_list.end());
        }
        root = get_new_node();
        _cur_state = root;
    }

    int node_count() const {
        return std::min(_node_count, static_cast<int>(nodes.size()));
    }

    std::string dump_summary_json(int top_k = 64) const {
        top_k = std::max(top_k, 1);
        auto all_nodes = reachable_nodes();
        std::map<int, int> depth_counts;
        int max_depth = 0;
        for (auto node : all_nodes) {
            depth_counts[node->depth]++;
            max_depth = std::max(max_depth, node->depth);
        }

        std::vector<TrieNode*> root_children;
        for (const auto& [_, child] : root->children) {
            root_children.push_back(child);
        }
        std::sort(root_children.begin(), root_children.end(), [](TrieNode* a, TrieNode* b) {
            if (a->freq != b->freq) {
                return a->freq > b->freq;
            }
            return a->token < b->token;
        });

        std::vector<TrieNode*> path_nodes;
        for (auto node : all_nodes) {
            if (node != root && node->children.empty()) {
                path_nodes.push_back(node);
            }
        }
        std::sort(path_nodes.begin(), path_nodes.end(), [](TrieNode* a, TrieNode* b) {
            if (a->freq != b->freq) {
                return a->freq > b->freq;
            }
            if (a->depth != b->depth) {
                return a->depth > b->depth;
            }
            return a->token < b->token;
        });

        std::ostringstream out;
        out << "{";
        out << "\"root_id\":" << node_id(root);
        out << ",\"current_state_id\":" << node_id(_cur_state);
        out << ",\"capacity\":" << nodes.size();
        out << ",\"node_count\":" << all_nodes.size();
        out << ",\"allocated_count\":" << node_count();
        out << ",\"max_depth\":" << max_depth;
        out << ",\"depth_counts\":{";
        bool first = true;
        for (const auto& [depth, count] : depth_counts) {
            if (!first) {
                out << ",";
            }
            first = false;
            out << "\"" << depth << "\":" << count;
        }
        out << "}";
        out << ",\"root_children\":[";
        for (int i = 0; i < std::min(top_k, static_cast<int>(root_children.size())); ++i) {
            if (i > 0) {
                out << ",";
            }
            append_node_json(out, root_children[i]);
        }
        out << "]";
        out << ",\"top_paths\":[";
        for (int i = 0; i < std::min(top_k, static_cast<int>(path_nodes.size())); ++i) {
            if (i > 0) {
                out << ",";
            }
            append_node_json(out, path_nodes[i]);
        }
        out << "]";
        out << "}";
        return out.str();
    }

    std::string dump_subtree_json(int node_id_value = -1, int depth_limit = 2, int child_top_k = 64) {
        depth_limit = std::max(depth_limit, 0);
        child_top_k = std::max(child_top_k, 1);
        TrieNode* start = node_from_id(node_id_value);
        if (start == nullptr) {
            throw std::invalid_argument("Invalid trie node id");
        }

        std::vector<TrieNode*> subtree_nodes;
        std::queue<std::pair<TrieNode*, int>> q;
        q.push({start, 0});
        while (!q.empty()) {
            auto [node, rel_depth] = q.front();
            q.pop();
            subtree_nodes.push_back(node);
            if (rel_depth >= depth_limit) {
                continue;
            }
            std::vector<TrieNode*> children;
            for (const auto& [_, child] : node->children) {
                children.push_back(child);
            }
            std::sort(children.begin(), children.end(), [](TrieNode* a, TrieNode* b) {
                if (a->freq != b->freq) {
                    return a->freq > b->freq;
                }
                return a->token < b->token;
            });
            for (int i = 0; i < std::min(child_top_k, static_cast<int>(children.size())); ++i) {
                q.push({children[i], rel_depth + 1});
            }
        }

        std::ostringstream out;
        out << "{";
        out << "\"root_id\":" << node_id(root);
        out << ",\"start_id\":" << node_id(start);
        out << ",\"depth_limit\":" << depth_limit;
        out << ",\"child_top_k\":" << child_top_k;
        out << ",\"nodes\":[";
        for (size_t i = 0; i < subtree_nodes.size(); ++i) {
            if (i > 0) {
                out << ",";
            }
            append_node_json(out, subtree_nodes[i]);
        }
        out << "]";
        out << ",\"edges\":[";
        bool first = true;
        for (auto parent : subtree_nodes) {
            std::vector<TrieNode*> children;
            for (const auto& [_, child] : parent->children) {
                if (std::find(subtree_nodes.begin(), subtree_nodes.end(), child) != subtree_nodes.end()) {
                    children.push_back(child);
                }
            }
            std::sort(children.begin(), children.end(), [](TrieNode* a, TrieNode* b) {
                if (a->freq != b->freq) {
                    return a->freq > b->freq;
                }
                return a->token < b->token;
            });
            for (auto child : children) {
                if (!first) {
                    out << ",";
                }
                first = false;
                out << "{\"source\":" << node_id(parent) << ",\"target\":" << node_id(child) << ",\"token\":" << child->token << "}";
            }
        }
        out << "]";
        out << "}";
        return out.str();
    }

    void insert(const std::vector<int>& pattern, int freq = 1) {
        TrieNode* u = root;
        u->freq += freq;
        for (int token : pattern) {
            touch(u); // Touch the current node
            if (!u->children.count(token)) {
                TrieNode* new_node = get_new_node();
                new_node->parent = u;
                new_node->token = token;
                new_node->depth = u->depth + 1;
                u->children[token] = new_node;
            }
            u = u->children[token];
            u->freq += freq;
        }
        touch(u); // Touch the leaf node
    }

    void reset(TrieNode* new_state = nullptr) {
        if (new_state == nullptr) {
            new_state = root; // Reset to root if no state is provided
        }
        if (!lru_map.count(new_state) || new_state != root && new_state->token == -1) {
            throw std::runtime_error("Not a valid state");
        }
        _cur_state = new_state;
        touch(_cur_state);
    }

    DraftBuffer flatten() {
        // Initialize the buffer
        DraftBuffer buf;

        int trie_size = node_count() - 1; // Without root

        buf.attn_mask.resize(trie_size);

        for (int i = 0; i < trie_size; i++) {
            buf.attn_mask[i].resize(trie_size);
        }

        std::queue<TrieNode*> q; // Queue for BFS

        std::map<TrieNode*, int> seq_pos;

        int visited = 0;

        for (const auto& [_, child] : root->children) {
            q.push(child);
        }

        while (!q.empty()) {
            auto u = q.front();

            q.pop();

            seq_pos[u] = visited++; // Assign position in BFS sequence

            auto parent = u->parent;

            auto pos_u = visited - 1, pos_parent = seq_pos[parent];

            buf.position_ids.push_back(u->depth - 1);
            buf.tree_candidates.push_back(u->token);

            if (parent != root) {
                std::copy(buf.attn_mask[pos_parent].begin(), buf.attn_mask[pos_parent].end(), buf.attn_mask[pos_u].begin());
            }

            buf.attn_mask[pos_u][pos_u] = 1;

            for (const auto& [_, child] : u->children) {
                q.emplace(child);
            }

            if (u->children.empty()) { // Leaf node
                std::vector<int> candidate;
                std::vector<int> indices;

                while (u != root) {
                    candidate.push_back(u->token);
                    indices.push_back(seq_pos[u]);
                    u = u->parent;
                }

                // leaf to root -> root to leaf
                buf.candidates.emplace_back(candidate.rbegin(), candidate.rend());
                buf.retrieve_indices.emplace_back(indices.rbegin(), indices.rend());
            }
        }

        return buf;
    }
};

class Automaton : public Trie {
private:
    int min_depth;
    std::unique_ptr<TokenBin> token_bin = nullptr;

public:
    Automaton(int max_nodes, int min_depth = 2) : Trie(max_nodes), min_depth(min_depth) {
        min_depth = std::max(min_depth, 1);
    }

    void init_logits(int vocab_size, int top_k) {
        token_bin = std::make_unique<TokenBin>(vocab_size, top_k);
    }

    void update(const std::vector<int>& input_ids, const std::vector<std::vector<int>>& adj_vectors) {
        if (token_bin) {
            token_bin->update(input_ids, adj_vectors);
        }
    }

    void build() {
        std::queue<TrieNode*> q;
        for (const auto& [_, child] : root->children) {
            child->fail = root;
            q.push(child);
        }
        while (!q.empty()) {
            TrieNode* cur = q.front();
            q.pop();
            for (const auto& [token, child] : cur->children) {
                TrieNode* f = cur->fail;
                while (f != root && !f->children.count(token)) {
                    f = f->fail;
                }
                if (f->children.count(token)) {
                    child->fail = f->children[token];
                } else {
                    child->fail = root;
                }
                q.push(child);
            }
        }
    }

    void trans_tokens(const std::vector<int>& tokens) {
        auto& u = _cur_state;
        for (const auto& token : tokens) {
            touch(u); // Touch the current node
            if (!u->children.count(token)) { // Might switch to another sub-Trie
                while (u != root && !u->children.count(token)) {
                    u = u->fail; // Keep going up the trie until we find a match or reach the root
                }
                touch_prefix(u); // Update the prefix after fail transition
            }
            if (u->children.count(token)) { // Otherwise we reach the root
                u = u->children[token];
            }
        }
        touch(u); // Touch the final state after processing all tokens
    }

    DraftBuffer retrieve(int next_token, int max_num_draft, bool is_chain = false) {
        if (max_num_draft <= 0) {
            throw std::invalid_argument("max_num_draft must be greater than 0");
        }

        auto u = _cur_state;

        std::vector<TrieNode*> borders;

        bool state_updated = false;

        // Get borders
        while (u != root) {
            if (u->children.count(next_token)) {
                auto v = u->children[next_token];
                if (v->depth >= min_depth && (borders.empty() || !is_chain)) {
                    borders.push_back(v);
                }
                if (!state_updated) {
                    _cur_state = v;
                    state_updated = true;
                }
            }
            u = u->fail; // Backtrack to the fail state
        }

        if (root->children.count(next_token)) {
            auto v = root->children[next_token];
            if (v->depth >= min_depth && (borders.empty() || !is_chain)) {
                borders.push_back(v);
            }
            if (!state_updated) {
                _cur_state = v;
                state_updated = true;
            }
        }

        for (auto node : borders) {
            touch_prefix(node); // Touch the border nodes
        }

        std::nth_element(borders.begin(), borders.begin() + std::min(max_num_draft, static_cast<int>(borders.size())), borders.end(),
            [this](TrieNode* a, TrieNode* b) { return a->freq > b->freq; }); // Sort borders based on frequency (decending order)

        // ((-freq, depth), (u, start_u))
        std::priority_queue<std::pair<std::pair<int, int>, std::pair<TrieNode*, TrieNode*>>> top_k; // Min-heap to keep track of the top_k nodes based on frequency

        std::queue<std::pair<TrieNode*, TrieNode*>> q; // (u, start_u) (of the sub-trie)

        for (const auto& border : borders) {
            q.emplace(border, border);
        }

        std::vector<std::pair<TrieNode*, TrieNode*>> current_layer; // (u, start_u)
        int current_depth = 0;

        // First BFS to find the top-k nodes based on frequency
        while (!q.empty()) {
            auto u = q.front().first, start_u = q.front().second;

            q.pop();

            auto depth = u->depth - start_u->depth;

            if (depth > current_depth) {
                bool updated = false;
                for (const auto& [v, start_v] : current_layer) {
                    if (top_k.size() < max_num_draft || v->freq > -top_k.top().first.first) {
                        updated = true;
                        top_k.emplace(std::make_pair(-v->freq, v->depth), std::make_pair(v, start_v));
                        if (top_k.size() > max_num_draft) {
                            top_k.pop(); // Maintain the size of the heap
                        }
                    }
                }
                current_layer.clear();
                current_depth = depth;
                if (!updated) {
                    break; // Note that the freq is non-increasing, so if not updated, break the BFS
                }
            }

            current_layer.emplace_back(u, start_u);

            if (!is_chain) {
                for (const auto& [_, child] : u->children) {
                    q.emplace(child, start_u);
                }
            } else {
                int max_child_freq = -1;
                TrieNode* max_child = nullptr;
                for (const auto& [_, child] : u->children) {
                    if (child->freq > max_child_freq) {
                        max_child_freq = child->freq;
                        max_child = child;
                    }
                }
                if (max_child) {
                    q.emplace(max_child, start_u);
                }
            }
        }

        // Process the last layer
        for (const auto& [v, start_v] : current_layer) {
            if (top_k.size() < max_num_draft || v->freq > -top_k.top().first.first) {
                top_k.emplace(std::make_pair(-v->freq, v->depth), std::make_pair(v, start_v));
                if (top_k.size() > max_num_draft) {
                    top_k.pop(); // Maintain the size of the heap
                }
            }
        }

        std::set<std::pair<TrieNode*, TrieNode*>> selected; // (u, start_u)

        while (!top_k.empty()) {
            auto [_, pair] = top_k.top();
            top_k.pop();
            selected.insert(pair);
        }
        int ac_selected_count = static_cast<int>(selected.size());

        // Including an empty node for root
        Trie candidate_trie(max_num_draft + 1);

        std::vector<int> candidate;
        candidate.push_back(next_token); // In case no border is selected

        bool tokenbin_used = false;
        int tokenbin_budget = std::max(0, max_num_draft - ac_selected_count);
        int tokenbin_candidate_count = 0;
        for (auto [u, start_u] : selected) {
            bool is_candidate_leaf = true;

            for (const auto& [_, child] : u->children) {
                if (selected.count({child, start_u}) > 0) {
                    is_candidate_leaf = false;
                }
            }

            if (is_candidate_leaf) { // Leaf node
                candidate.clear();

                while (u != start_u) {
                    candidate.push_back(u->token);
                    u = u->parent;
                }

                // Current root
                candidate.push_back(u->token);
                std::reverse(candidate.begin(), candidate.end()); // Reverse to get the correct order
                candidate_trie.insert(candidate);
            }
        }

        if (token_bin) {
            // Same root, node count + 1
            tokenbin_used = true;
            auto aux_candidates = token_bin->retrieve(is_chain ? candidate.back() : next_token, tokenbin_budget, is_chain);
            tokenbin_candidate_count = static_cast<int>(aux_candidates.size());
            for (auto aux_candidate : aux_candidates) {
                if (is_chain) {
                    aux_candidate.insert(aux_candidate.begin(), candidate.begin(), candidate.end() - 1);
                }
                candidate_trie.insert(aux_candidate);
            }
        }

        bool fallback_used = false;
        if (candidate_trie.node_count() == 1) { // Only root
            fallback_used = true;
            candidate_trie.insert(candidate); // Insert the fallback candidate
        }

        auto buf = candidate_trie.flatten(); // Flatten the candidate Trie to get the draft buffer
        buf.ac_selected_count = ac_selected_count;
        buf.tokenbin_budget = tokenbin_used ? tokenbin_budget : 0;
        buf.tokenbin_candidate_count = tokenbin_candidate_count;
        buf.fallback_used = fallback_used;
        return buf;
    }
};
