// MiniChess6 native engine: 6x6 chess without rooks (no castling, single-step pawns,
// promotion to Q/B/N). Stockfish-style: alpha-beta search (PVS, transposition table,
// null move, LMR, futility, quiescence) with an NNUE evaluation, Lazy-SMP multi-threading
// and stability-based time management. Port of web/search.js; same NNUE weight files.
//
// Usage:  minichess6                       UCI-style protocol on stdin/stdout
//         minichess6 datagen key=value...  self-play training data
//         minichess6 match key=value...    engine-vs-engine match
//         minichess6 bench | perft N
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace std;
typedef uint64_t u64;

namespace mc {

constexpr int S = 6, NSQ = 36;
enum { PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING };
constexpr int MATE = 30000, MATE_BOUND = 29000, INF = 32000, MAXPLY = 96, MAXH = 4096, MAXMOVES = 192;
constexpr int NFEAT = 12 * NSQ;
const char* START_FEN = "nbqkbn/pppppp/6/6/PPPPPP/NBQKBN w - - 0 1";

int RAYS[NSQ][8][6], RAYLEN[NSQ][8];
int KNT[NSQ][8], KNN[NSQ], KGT[NSQ][8], KGN[NSQ];
int PATT[2][NSQ][2], PATN[2][NSQ];
int FLIPSQ[NSQ];
const int DIRS[8][2] = {{0, 1}, {1, 1}, {1, 0}, {1, -1}, {0, -1}, {-1, -1}, {-1, 0}, {-1, 1}};
const int KNM[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
const int ROOKD[4] = {0, 2, 4, 6}, BISHD[4] = {1, 3, 5, 7};
const int VAL[7] = {0, 100, 310, 320, 500, 900, 0};
u64 ZOB[13][NSQ], ZSIDE;

inline bool on(int f, int r) { return f >= 0 && f < S && r >= 0 && r < S; }

// hand-crafted evaluation tables (white's view)
int PST_MG[7][NSQ], PST_EG[7][NSQ];
const int PASSED_MG[6] = {0, 0, 12, 28, 60, 0}, PASSED_EG[6] = {0, 0, 30, 70, 150, 0};
const int VMG[7] = {0, 90, 310, 320, 480, 900, 0}, VEG[7] = {0, 120, 290, 310, 520, 920, 0};
const int PHASE[7] = {0, 0, 1, 1, 2, 4, 0};
constexpr int PHASE_MAX = 16;

int jsround(double x) { return (int)floor(x + 0.5); }
int cen(int s, double k) { return jsround(k * (3 - (fabs(s % S - 2.5) + fabs(s / S - 2.5)))); }

void init_tables() {
    for (int s = 0; s < NSQ; s++) {
        int f = s % S, r = s / S;
        for (int d = 0; d < 8; d++) {
            int x = f + DIRS[d][0], y = r + DIRS[d][1], n = 0;
            while (on(x, y)) { RAYS[s][d][n++] = y * S + x; x += DIRS[d][0]; y += DIRS[d][1]; }
            RAYLEN[s][d] = n;
        }
        KGN[s] = 0;
        for (int d = 0; d < 8; d++) if (on(f + DIRS[d][0], r + DIRS[d][1])) KGT[s][KGN[s]++] = (r + DIRS[d][1]) * S + f + DIRS[d][0];
        KNN[s] = 0;
        for (int d = 0; d < 8; d++) if (on(f + KNM[d][0], r + KNM[d][1])) KNT[s][KNN[s]++] = (r + KNM[d][1]) * S + f + KNM[d][0];
        PATN[0][s] = PATN[1][s] = 0;
        for (int df = -1; df <= 1; df += 2) {
            if (on(f + df, r - 1)) PATT[0][s][PATN[0][s]++] = (r - 1) * S + f + df;
            if (on(f + df, r + 1)) PATT[1][s][PATN[1][s]++] = (r + 1) * S + f + df;
        }
        FLIPSQ[s] = (S - 1 - r) * S + f;
    }
    u64 seed = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&]() { seed += 0x9E3779B97F4A7C15ULL; u64 z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); };
    for (int p = 0; p < 13; p++) for (int s = 0; s < NSQ; s++) ZOB[p][s] = rnd();
    ZSIDE = rnd();
    const int PAWN_ADV_MG[6] = {0, 0, 6, 16, 38, 0}, PAWN_ADV_EG[6] = {0, 0, 14, 34, 75, 0};
    for (int s = 0; s < NSQ; s++) {
        int r = s / S;
        PST_MG[PAWN][s] = PAWN_ADV_MG[r] + cen(s, 3); PST_EG[PAWN][s] = PAWN_ADV_EG[r];
        PST_MG[KNIGHT][s] = cen(s, 12); PST_EG[KNIGHT][s] = cen(s, 8);
        PST_MG[BISHOP][s] = cen(s, 6); PST_EG[BISHOP][s] = cen(s, 5);
        PST_MG[ROOK][s] = cen(s, 2); PST_EG[ROOK][s] = cen(s, 2);
        PST_MG[QUEEN][s] = cen(s, 3); PST_EG[QUEEN][s] = cen(s, 6);
        PST_MG[KING][s] = r == 0 ? 0 : r == 1 ? -20 : -45; PST_EG[KING][s] = cen(s, 10);
    }
}

// ------------------------------------------------------------------ moves
inline int mFrom(int m) { return m & 63; }
inline int mTo(int m) { return (m >> 6) & 63; }
inline int mPromo(int m) { return m >> 12; }
string sqName(int s) { return string(1, char('a' + s % S)) + char('1' + s / S); }
string uci(int m) {
    if (!m) return "0000";
    string r = sqName(mFrom(m)) + sqName(mTo(m));
    if (mPromo(m)) r += "..nbrqk"[mPromo(m)];
    return r;
}
int parseSq(const string& n) { return (n[1] - '1') * S + (n[0] - 'a'); }

// ------------------------------------------------------------------ NNUE
static int b64val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
static vector<float> b64floats(const string& s) {
    vector<uint8_t> bytes;
    bytes.reserve(s.size() * 3 / 4);
    int val = 0, bits = -8;
    for (char c : s) {
        int v = b64val(c);
        if (v < 0) continue;
        val = (val << 6) + v; bits += 6;
        if (bits >= 0) { bytes.push_back((val >> bits) & 0xFF); bits -= 8; }
    }
    vector<float> out(bytes.size() / 4);
    memcpy(out.data(), bytes.data(), out.size() * 4);
    return out;
}
static bool jsonField(const string& js, const string& key, string& out) {
    string pat = "\"" + key + "\"";
    size_t p = js.find(pat);
    if (p == string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == string::npos) return false;
    p++;
    while (p < js.size() && isspace((unsigned char)js[p])) p++;
    if (js[p] == '"') {
        size_t e = js.find('"', p + 1);
        out = js.substr(p + 1, e - p - 1);
    } else {
        size_t e = js.find_first_of(",}", p);
        out = js.substr(p, e - p);
    }
    return true;
}

struct NNUE {
    int H = 0, L2 = 0, L3 = 0;
    float scale = 250;
    string label;
    vector<float> w1, b1, w2, b2, w3, b3, w4, b4, p1;
    bool load(const string& path, string& err) {
        ifstream f(path, ios::binary);
        if (!f) { err = "cannot open " + path; return false; }
        stringstream ss; ss << f.rdbuf();
        string js = ss.str(), v;
        if (!jsonField(js, "format", v) || v != "minichess6-nnue-v1") { err = "not a MiniChess6 NNUE file"; return false; }
        jsonField(js, "H", v); H = atoi(v.c_str());
        jsonField(js, "L2", v); L2 = atoi(v.c_str());
        jsonField(js, "L3", v); L3 = atoi(v.c_str());
        jsonField(js, "scale", v); scale = (float)atof(v.c_str());
        if (jsonField(js, "label", v)) label = v;
        auto arr = [&](const char* k, vector<float>& dst, size_t n) {
            string s;
            if (!jsonField(js, k, s)) return false;
            dst = b64floats(s);
            return dst.size() == n;
        };
        bool ok = arr("w1", w1, (size_t)NFEAT * H) && arr("b1", b1, H) && arr("w2", w2, (size_t)L2 * 2 * H) &&
                  arr("b2", b2, L2) && arr("w3", w3, (size_t)L3 * L2) && arr("b3", b3, L3) && arr("w4", w4, L3) &&
                  arr("b4", b4, 1);
        if (!arr("p1", p1, NFEAT)) p1.assign(NFEAT, 0.f);
        if (!ok || H > 1024 || L2 > 64 || L3 > 64) { err = "bad weight sizes"; return false; }
        return true;
    }
    // acc: [white persp H | black persp H]; returns centipawns from the side to move's view
    float evaluate(const float* acc, int stm, float psqW, float psqB) const {
        float h1[2048], h2[64], h3[64];
        const float* a = stm == 1 ? acc : acc + H;
        const float* b = stm == 1 ? acc + H : acc;
        for (int i = 0; i < H; i++) h1[i] = min(max(a[i], 0.f), 1.f);
        for (int i = 0; i < H; i++) h1[H + i] = min(max(b[i], 0.f), 1.f);
        const int I2 = 2 * H;
        for (int o = 0; o < L2; o++) {
            const float* w = &w2[(size_t)o * I2];
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (int i = 0; i < I2; i++) s += w[i] * h1[i];
            s += b2[o];
            h2[o] = min(max(s, 0.f), 1.f);
        }
        for (int o = 0; o < L3; o++) {
            const float* w = &w3[(size_t)o * L2];
            float s = b3[o];
            for (int i = 0; i < L2; i++) s += w[i] * h2[i];
            h3[o] = min(max(s, 0.f), 1.f);
        }
        float y = b4[0] + (stm == 1 ? psqW - psqB : psqB - psqW) / 2;
        for (int i = 0; i < L3; i++) y += w4[i] * h3[i];
        return y * scale;
    }
};

inline int featIdx(int c, int piece, int sq) {
    bool own = (piece > 0) == (c == 0);
    int t = piece > 0 ? piece : -piece;
    return ((own ? 0 : 6) + t - 1) * NSQ + (c == 0 ? sq : FLIPSQ[sq]);
}

// ------------------------------------------------------------------ board
struct Board {
    int8_t b[NSQ];
    int stm = 1, hm = 0, sp = 0;
    u64 key = 0;
    int ksq[2] = {0, 0};
    int cnt[13];
    vector<u64> hist = vector<u64>(MAXH);
    vector<int> mvS = vector<int>(MAXH), hmS = vector<int>(MAXH);
    vector<int8_t> capS = vector<int8_t>(MAXH), pcS = vector<int8_t>(MAXH);
    const NNUE* nn = nullptr;
    int H = 0, H2 = 0;
    vector<float> acc, psq;
    // evaluation cache
    static constexpr int EC = 1 << 16;
    vector<u64> ecKey;
    vector<int16_t> ecVal;

    void setNNUE(const NNUE* n) {
        nn = n;
        if (n) { H = n->H; H2 = 2 * H; acc.assign((size_t)MAXH * H2, 0.f); psq.assign(MAXH * 2, 0.f); }
        ecKey.assign(EC, 0); ecVal.assign(EC, 0);
    }
    void load(const int8_t* board, int side, int halfmove) {
        memcpy(b, board, NSQ); stm = side; hm = halfmove; sp = 0; key = 0;
        memset(cnt, 0, sizeof cnt);
        for (int s = 0; s < NSQ; s++) {
            int p = b[s];
            if (!p) continue;
            cnt[p + 6]++; key ^= ZOB[p + 6][s];
            if (p == KING) ksq[0] = s; else if (p == -KING) ksq[1] = s;
        }
        if (stm == -1) key ^= ZSIDE;
        refresh();
        fill(ecKey.begin(), ecKey.end(), 0);
    }
    void refresh() {
        if (!nn) return;
        float* a = &acc[(size_t)sp * H2];
        for (int c = 0; c < 2; c++) {
            float* o = a + c * H;
            float ps = 0;
            for (int i = 0; i < H; i++) o[i] = nn->b1[i];
            for (int s = 0; s < NSQ; s++) {
                int p = b[s];
                if (!p) continue;
                int fi = featIdx(c, p, s);
                const float* w = &nn->w1[(size_t)fi * H];
                for (int i = 0; i < H; i++) o[i] += w[i];
                ps += nn->p1[fi];
            }
            psq[sp * 2 + c] = ps;
        }
    }
    bool attacked(int sq, int by) const {
        int side = by == 1 ? 0 : 1;
        for (int i = 0; i < PATN[side][sq]; i++) if (b[PATT[side][sq][i]] == by * PAWN) return true;
        for (int i = 0; i < KNN[sq]; i++) if (b[KNT[sq][i]] == by * KNIGHT) return true;
        for (int i = 0; i < KGN[sq]; i++) if (b[KGT[sq][i]] == by * KING) return true;
        const int q = by * QUEEN, rk = by * ROOK, bi = by * BISHOP;
        for (int k = 0; k < 4; k++) {
            int d = ROOKD[k];
            for (int i = 0; i < RAYLEN[sq][d]; i++) { int p = b[RAYS[sq][d][i]]; if (p) { if (p == rk || p == q) return true; break; } }
            d = BISHD[k];
            for (int i = 0; i < RAYLEN[sq][d]; i++) { int p = b[RAYS[sq][d][i]]; if (p) { if (p == bi || p == q) return true; break; } }
        }
        return false;
    }
    bool inCheck() const { return attacked(ksq[stm == 1 ? 0 : 1], -stm); }
    // pseudo-legal moves; noisyOnly = captures + promotions
    int gen(int* list, int n, bool noisyOnly) const {
        const int t = stm, last = t == 1 ? S - 1 : 0, step = S * t;
        for (int sq = 0; sq < NSQ; sq++) {
            int p = b[sq] * t;
            if (p <= 0) continue;
            if (p == PAWN) {
                int to = sq + step, f = sq % S;
                if (to < 0 || to >= NSQ) continue;
                bool promo = to / S == last;
                if (b[to] == 0 && (promo || !noisyOnly)) {
                    if (promo) { list[n++] = sq | (to << 6) | (QUEEN << 12); list[n++] = sq | (to << 6) | (KNIGHT << 12); list[n++] = sq | (to << 6) | (BISHOP << 12); }
                    else list[n++] = sq | (to << 6);
                }
                for (int df = -1; df <= 1; df += 2) {
                    if (f + df < 0 || f + df >= S) continue;
                    int c = to + df;
                    if (b[c] * t < 0) {
                        if (promo) { list[n++] = sq | (c << 6) | (QUEEN << 12); list[n++] = sq | (c << 6) | (KNIGHT << 12); list[n++] = sq | (c << 6) | (BISHOP << 12); }
                        else list[n++] = sq | (c << 6);
                    }
                }
            } else if (p == KNIGHT || p == KING) {
                const int* tg = p == KNIGHT ? KNT[sq] : KGT[sq];
                int nt = p == KNIGHT ? KNN[sq] : KGN[sq];
                for (int i = 0; i < nt; i++) { int to = tg[i], q = b[to] * t; if (q < 0 || (q == 0 && !noisyOnly)) list[n++] = sq | (to << 6); }
            } else {
                int d0 = p == ROOK ? 0 : p == BISHOP ? 1 : 0, dstep = p == QUEEN ? 1 : 2;
                for (int d = d0; d < 8; d += dstep) {
                    for (int i = 0; i < RAYLEN[sq][d]; i++) {
                        int to = RAYS[sq][d][i], q = b[to] * t;
                        if (q > 0) break;
                        if (q < 0) { list[n++] = sq | (to << 6); break; }
                        if (!noisyOnly) list[n++] = sq | (to << 6);
                    }
                }
            }
        }
        return n;
    }
    void accMove(int piece, int from, int to, int newPiece, int cap) {
        const float* w1 = nn->w1.data();
        const float* p1 = nn->p1.data();
        float* src = &acc[(size_t)sp * H2];
        float* dst = src + H2;
        int ps = sp * 2;
        for (int c = 0; c < 2; c++) {
            const float* s = src + c * H;
            float* o = dst + c * H;
            int fa = featIdx(c, piece, from), fb = featIdx(c, newPiece, to);
            const float* wa = w1 + (size_t)fa * H;
            const float* wb = w1 + (size_t)fb * H;
            if (cap) {
                int fk = featIdx(c, cap, to);
                const float* wk = w1 + (size_t)fk * H;
                for (int i = 0; i < H; i++) o[i] = s[i] + wb[i] - wa[i] - wk[i];
                psq[ps + 2 + c] = psq[ps + c] + p1[fb] - p1[fa] - p1[fk];
            } else {
                for (int i = 0; i < H; i++) o[i] = s[i] + wb[i] - wa[i];
                psq[ps + 2 + c] = psq[ps + c] + p1[fb] - p1[fa];
            }
        }
    }
    // make a pseudo-legal move; returns false if it leaves the mover in check (still unmake!)
    bool make(int m) {
        int f = m & 63, t = (m >> 6) & 63, pr = m >> 12, p = b[f], cap = b[t], s0 = stm;
        hist[sp] = key; mvS[sp] = m; capS[sp] = (int8_t)cap; pcS[sp] = (int8_t)p; hmS[sp] = hm;
        int np = pr ? pr * s0 : p;
        if (nn) accMove(p, f, t, np, cap);
        key ^= ZOB[p + 6][f] ^ ZOB[np + 6][t] ^ ZSIDE;
        if (cap) { key ^= ZOB[cap + 6][t]; cnt[cap + 6]--; }
        if (pr) { cnt[p + 6]--; cnt[np + 6]++; }
        b[t] = (int8_t)np; b[f] = 0;
        if (p == KING) ksq[0] = t; else if (p == -KING) ksq[1] = t;
        hm = (cap || p == PAWN || p == -PAWN) ? 0 : hm + 1;
        sp++; stm = -s0;
        return !attacked(ksq[s0 == 1 ? 0 : 1], -s0);
    }
    void unmake() {
        int s = --sp, m = mvS[s], f = m & 63, t = (m >> 6) & 63, p = pcS[s], cap = capS[s];
        stm = -stm;
        if (m >> 12) { cnt[b[t] + 6]--; cnt[p + 6]++; }
        if (cap) cnt[cap + 6]++;
        b[f] = (int8_t)p; b[t] = (int8_t)cap;
        if (p == KING) ksq[0] = f; else if (p == -KING) ksq[1] = f;
        hm = hmS[s]; key = hist[s];
    }
    void makeNull() {
        hist[sp] = key; mvS[sp] = 0; hmS[sp] = hm;
        if (nn) {
            memcpy(&acc[(size_t)(sp + 1) * H2], &acc[(size_t)sp * H2], sizeof(float) * H2);
            psq[sp * 2 + 2] = psq[sp * 2]; psq[sp * 2 + 3] = psq[sp * 2 + 1];
        }
        key ^= ZSIDE; stm = -stm; sp++; hm = 0;
    }
    void unmakeNull() { int s = --sp; stm = -stm; hm = hmS[s]; key = hist[s]; }
    bool isRepetition() const {
        int lim = max(0, sp - hm);
        for (int i = sp - 2; i >= lim; i -= 2) if (hist[i] == key) return true;
        return false;
    }
    int repetitionCount() const {
        int c = 1, lim = max(0, sp - hm);
        for (int i = sp - 2; i >= lim; i -= 2) if (hist[i] == key) c++;
        return c;
    }
    bool insufficient() const {
        if (cnt[7] || cnt[5] || cnt[11] || cnt[1] || cnt[10] || cnt[2]) return false;
        return cnt[8] + cnt[9] + cnt[4] + cnt[3] <= 1;
    }
    bool hasPieces(int side) const {
        return side == 1 ? (cnt[8] + cnt[9] + cnt[10] + cnt[11]) > 0 : (cnt[4] + cnt[3] + cnt[2] + cnt[1]) > 0;
    }
    int hce() const;
    int evaluate() {
        if (!nn) return hce();
        int i = (int)(key & (EC - 1));
        if (ecKey[i] == key) return ecVal[i];
        float v = nn->evaluate(&acc[(size_t)sp * H2], stm, psq[sp * 2], psq[sp * 2 + 1]);
        int iv = (int)lrintf(v);
        iv = max(-MATE_BOUND + 1, min(MATE_BOUND - 1, iv));
        ecKey[i] = key; ecVal[i] = (int16_t)iv;
        return iv;
    }
    vector<int> legalMoves() {
        int list[MAXMOVES], n = gen(list, 0, false);
        vector<int> out;
        for (int i = 0; i < n; i++) { if (make(list[i])) out.push_back(list[i]); unmake(); }
        return out;
    }
    int parseMove(const string& u) {
        if (u.size() < 4) return 0;
        int promo = 0;
        if (u.size() > 4) { char c = u[4]; promo = c == 'q' ? QUEEN : c == 'b' ? BISHOP : c == 'n' ? KNIGHT : c == 'r' ? ROOK : 0; }
        int m = parseSq(u.substr(0, 2)) | (parseSq(u.substr(2, 2)) << 6) | (promo << 12);
        for (int x : legalMoves()) if (x == m) return m;
        return 0;
    }
    bool setup(const string& fen, const vector<string>& moves, string& err) {
        int8_t bd[NSQ] = {0};
        istringstream is(fen);
        string place, side, cast, ep;
        int halfm = 0;
        is >> place >> side >> cast >> ep >> halfm;
        int r = S - 1, f = 0;
        for (char ch : place) {
            if (ch == '/') { if (f != S) { err = "bad FEN"; return false; } r--; f = 0; continue; }
            if (isdigit((unsigned char)ch)) { f += ch - '0'; continue; }
            const char* pcs = "PNBRQK";
            const char* q = strchr(pcs, toupper(ch));
            if (!q || f >= S || r < 0) { err = "bad FEN"; return false; }
            int t = (int)(q - pcs) + 1;
            bd[r * S + f] = (int8_t)(isupper((unsigned char)ch) ? t : -t);
            f++;
        }
        if (r != 0 || f != S) { err = "bad FEN"; return false; }
        load(bd, side == "b" ? -1 : 1, halfm);
        for (auto& u : moves) {
            int m = parseMove(u);
            if (!m) { err = "illegal move " + u; return false; }
            make(m);
        }
        return true;
    }
    string boardString() const {
        static const char* CH = "kqrbnp.PNBRQK";
        string s;
        for (int i = 0; i < NSQ; i++) s += CH[b[i] + 6];
        return s;
    }
};

int Board::hce() const {
    int mg = 0, eg = 0, phase = 0;
    int pawnsW[S] = {0}, pawnsB[S] = {0};
    int bishW = 0, bishB = 0;
    for (int s = 0; s < NSQ; s++) {
        if (b[s] == PAWN) pawnsW[s % S] |= 1 << (s / S);
        else if (b[s] == -PAWN) pawnsB[s % S] |= 1 << (s / S);
    }
    for (int s = 0; s < NSQ; s++) {
        int p = b[s];
        if (!p) continue;
        int a = p > 0 ? p : -p, sg = p > 0 ? 1 : -1, ws = p > 0 ? s : FLIPSQ[s];
        phase += PHASE[a];
        int m = VMG[a] + PST_MG[a][ws], e = VEG[a] + PST_EG[a][ws];
        if (a == PAWN) {
            int f = s % S, r = s / S, rr = p > 0 ? r : S - 1 - r;
            const int* enemy = p > 0 ? pawnsB : pawnsW;
            const int* own = p > 0 ? pawnsW : pawnsB;
            int aheadMask = p > 0 ? (0x3f & ~((2 << r) - 1)) : ((1 << r) - 1);
            bool blocked = (enemy[f] & aheadMask) != 0;
            if (f > 0 && (enemy[f - 1] & aheadMask)) blocked = true;
            if (f < S - 1 && (enemy[f + 1] & aheadMask)) blocked = true;
            if (!blocked) {
                m += PASSED_MG[rr]; e += PASSED_EG[rr];
                int front = s + S * sg;
                if (front >= 0 && front < NSQ && b[front]) { m -= PASSED_MG[rr] >> 1; e -= PASSED_EG[rr] >> 1; }
            }
            if ((own[f] & ~(1 << r)) != 0) { m -= 10; e -= 15; }
            bool iso = (f == 0 || !own[f - 1]) && (f == S - 1 || !own[f + 1]);
            if (iso) { m -= 8; e -= 10; }
        } else if (a == BISHOP) { if (p > 0) bishW++; else bishB++; }
        if (a == KNIGHT || a == BISHOP || a == QUEEN) {
            int mob = 0;
            if (a == KNIGHT) { for (int i = 0; i < KNN[s]; i++) if (b[KNT[s][i]] * sg <= 0) mob++; }
            else {
                int dstep = a == BISHOP ? 2 : 1, d0 = a == BISHOP ? 1 : 0;
                for (int d = d0; d < 8; d += dstep)
                    for (int i = 0; i < RAYLEN[s][d]; i++) { int q = b[RAYS[s][d][i]] * sg; if (q > 0) break; mob++; if (q < 0) break; }
            }
            int k = a == QUEEN ? 2 : 4;
            m += k * (mob - 3); e += k * (mob - 3);
        }
        mg += sg * m; eg += sg * e;
    }
    if (bishW >= 2) { mg += 25; eg += 35; }
    if (bishB >= 2) { mg -= 25; eg -= 35; }
    int ph = min(phase, PHASE_MAX);
    double sc = (double)(mg * ph + eg * (PHASE_MAX - ph)) / PHASE_MAX;
    return jsround(sc) * stm + 8;
}

// ------------------------------------------------------------------ transposition table (lock-less, shared)
enum { EXACT = 0, LOWER = 1, UPPER = 2 };
struct TT {
    struct Entry { atomic<u64> k, d; };
    unique_ptr<Entry[]> e;
    size_t mask = 0;
    void resize(size_t mb) {
        size_t n = 1;
        while (n * 2 * sizeof(Entry) <= mb * 1024 * 1024) n *= 2;
        e.reset(new Entry[n]);
        mask = n - 1;
        clear();
    }
    void clear() { for (size_t i = 0; i <= mask; i++) { e[i].k.store(0, memory_order_relaxed); e[i].d.store(0, memory_order_relaxed); } }
    // data: move 16 | score 16 | depth 8 | flag 2 | valid 1
    bool probe(u64 key, int& move, int& score, int& depth, int& flag) const {
        const Entry& x = e[key & mask];
        u64 d = x.d.load(memory_order_relaxed), k = x.k.load(memory_order_relaxed);
        if ((k ^ d) != key || !(d >> 42 & 1)) return false;
        move = (int)(d & 0xFFFF);
        score = (int16_t)((d >> 16) & 0xFFFF);
        depth = (int)((d >> 32) & 0xFF);
        flag = (int)((d >> 40) & 3);
        return true;
    }
    void store(u64 key, int move, int score, int depth, int flag) {
        Entry& x = e[key & mask];
        u64 od = x.d.load(memory_order_relaxed), ok = x.k.load(memory_order_relaxed);
        bool same = (ok ^ od) == key && (od >> 42 & 1);
        if (same && (int)((od >> 32) & 0xFF) > depth && flag != EXACT) return;
        if (same && !move) move = (int)(od & 0xFFFF);
        u64 d = (u64)(move & 0xFFFF) | ((u64)(uint16_t)(int16_t)score << 16) | ((u64)min(depth, 255) << 32) | ((u64)flag << 40) | (1ULL << 42);
        x.d.store(d, memory_order_relaxed);
        x.k.store(key ^ d, memory_order_relaxed);
    }
};

// ------------------------------------------------------------------ search
using Clock = chrono::steady_clock;
inline long long nowMs() { return chrono::duration_cast<chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }

struct Limits {
    long long optimum = 0, maximum = 0;  // ms; optimum = 0 -> no adaptive time management
    long long nodes = 0;
    int depth = 0;
    bool infinite = false;
};

struct Info { int depth, score; long long nodes, ms; vector<int> pv; };

struct LMRTable { int8_t r[64][64]; LMRTable() { for (int d = 0; d < 64; d++) for (int m = 0; m < 64; m++) r[d][m] = (d && m) ? (int8_t)floor(0.6 + log(d) * log(m) / 2.2) : 0; } };
static LMRTable LMR;

struct Searcher {
    Board bd;
    TT* tt = nullptr;
    vector<int> list = vector<int>(MAXPLY * MAXMOVES), score = vector<int>(MAXPLY * MAXMOVES);
    int killers[MAXPLY][2];
    vector<int> hist = vector<int>(2 * 4096);
    vector<int> pv = vector<int>(MAXPLY * MAXPLY);
    int pvLen[MAXPLY];
    atomic<u64> nodes{0};
    atomic<bool>* stop = nullptr;
    bool isMain = true;
    int depthDone = 0;
    long long t0 = 0, hardDeadline = 0, maxNodes = 0;
    function<u64()> totalNodes;

    void clearHistory() { memset(killers, 0, sizeof killers); fill(hist.begin(), hist.end(), 0); }
    inline void countNode() {
        u64 n = nodes.load(memory_order_relaxed) + 1;
        nodes.store(n, memory_order_relaxed);
        if (isMain && (n & 1023) == 0 && depthDone >= 1) {
            if ((hardDeadline && nowMs() >= hardDeadline) || (maxNodes && (totalNodes ? totalNodes() : n) >= (u64)maxNodes))
                stop->store(true, memory_order_relaxed);
        }
    }
    void orderMoves(int start, int end, int ply, int ttMove) {
        int side = bd.stm == 1 ? 0 : 1, k1 = killers[ply][0], k2 = killers[ply][1];
        for (int i = start; i < end; i++) {
            int m = list[i], s;
            if (m == ttMove) s = 2000000;
            else {
                int cap = bd.b[(m >> 6) & 63], pr = m >> 12;
                if (cap) s = 1000000 + VAL[cap < 0 ? -cap : cap] * 16 - VAL[abs(bd.b[m & 63])] / 16;
                else if (pr == QUEEN) s = 950000;
                else if (pr) s = -100000;
                else if (m == k1) s = 900000;
                else if (m == k2) s = 899000;
                else s = hist[side * 4096 + (m & 4095)];
            }
            score[i] = s;
        }
    }
    inline int pick(int i, int end) {
        int bi = i, bs = score[i];
        for (int j = i + 1; j < end; j++) if (score[j] > bs) { bs = score[j]; bi = j; }
        if (bi != i) { swap(list[i], list[bi]); swap(score[i], score[bi]); }
        return list[i];
    }
    int qsearch(int alpha, int beta, int ply) {
        countNode();
        if (stop->load(memory_order_relaxed)) return 0;
        if (ply >= MAXPLY - 1) return bd.evaluate();
        if (bd.insufficient()) return 0;
        bool inCheck = bd.inCheck();
        int best = -INF, stand = -INF;
        if (!inCheck) {
            stand = bd.evaluate();
            if (stand >= beta) return stand;
            if (stand > alpha) alpha = stand;
            best = stand;
        }
        int start = ply * MAXMOVES, end = bd.gen(list.data(), start, !inCheck);
        orderMoves(start, end, ply, 0);
        int legal = 0;
        for (int i = start; i < end; i++) {
            int m = pick(i, end);
            if (!inCheck) {
                int cap = bd.b[(m >> 6) & 63];
                if ((m >> 12) && (m >> 12) != QUEEN) continue;
                if (cap && !(m >> 12) && stand + VAL[cap < 0 ? -cap : cap] + 180 < alpha) continue;
            }
            if (!bd.make(m)) { bd.unmake(); continue; }
            legal++;
            int sc = -qsearch(-beta, -alpha, ply + 1);
            bd.unmake();
            if (stop->load(memory_order_relaxed)) return 0;
            if (sc > best) { best = sc; if (sc > alpha) { alpha = sc; if (sc >= beta) break; } }
        }
        if (inCheck && legal == 0) return -MATE + ply;
        return best;
    }
    int negamax(int depth, int alpha, int beta, int ply, bool doNull) {
        countNode();
        if (stop->load(memory_order_relaxed)) return 0;
        bool pvNode = beta - alpha > 1;
        pvLen[ply] = ply;
        if (ply > 0) {
            if (bd.hm >= 100 || bd.isRepetition() || bd.insufficient()) return 0;
            alpha = max(alpha, -MATE + ply);
            beta = min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        bool inCheck = bd.inCheck();
        if (inCheck) depth++;
        if (depth <= 0) return qsearch(alpha, beta, ply);
        if (ply >= MAXPLY - 2) return bd.evaluate();
        int ttMove = 0, ttScore, ttDepth, ttFlag;
        if (tt->probe(bd.key, ttMove, ttScore, ttDepth, ttFlag)) {
            if (!pvNode && ply > 0 && ttDepth >= depth) {
                int sc = ttScore;
                if (sc > MATE_BOUND) sc -= ply; else if (sc < -MATE_BOUND) sc += ply;
                if (ttFlag == EXACT || (ttFlag == LOWER && sc >= beta) || (ttFlag == UPPER && sc <= alpha)) return sc;
            }
        } else ttMove = 0;
        int ev = (inCheck || pvNode) ? -INF : bd.evaluate();
        if (!pvNode && !inCheck && abs(beta) < MATE_BOUND) {
            if (depth <= 4 && ev - 85 * depth >= beta) return ev;
            if (doNull && depth >= 3 && ev >= beta && bd.hasPieces(bd.stm)) {
                int R = 2 + (depth >> 2) + (ev - beta > 200 ? 1 : 0);
                bd.makeNull();
                int sc = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1, false);
                bd.unmakeNull();
                if (stop->load(memory_order_relaxed)) return 0;
                if (sc >= beta) return sc >= MATE_BOUND ? beta : sc;
            }
        }
        int start = ply * MAXMOVES, end = bd.gen(list.data(), start, false);
        orderMoves(start, end, ply, ttMove);
        int side = bd.stm == 1 ? 0 : 1, k1 = killers[ply][0], k2 = killers[ply][1];
        int best = -INF, bestMove = 0, legal = 0, origAlpha = alpha;
        for (int i = start; i < end; i++) {
            int m = pick(i, end);
            bool quiet = bd.b[(m >> 6) & 63] == 0 && !(m >> 12);
            if (!bd.make(m)) { bd.unmake(); continue; }
            legal++;
            bool givesCheck = bd.inCheck();
            if (!pvNode && !inCheck && quiet && !givesCheck && legal > 1 && best > -MATE_BOUND) {
                if (depth <= 2 && ev + 110 * depth <= alpha) { bd.unmake(); continue; }
                if (depth <= 3 && legal > 3 + 3 * depth * depth) { bd.unmake(); continue; }
            }
            int sc;
            if (legal == 1) sc = -negamax(depth - 1, -beta, -alpha, ply + 1, true);
            else {
                int r = 0;
                if (depth >= 3 && quiet && !inCheck && !givesCheck && legal > 2) {
                    r = LMR.r[min(depth, 63)][min(legal, 63)];
                    if (pvNode) r--;
                    if (m == k1 || m == k2) r--;
                    r = max(0, min(r, depth - 2));
                }
                sc = -negamax(depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && r > 0) sc = -negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && sc < beta) sc = -negamax(depth - 1, -beta, -alpha, ply + 1, true);
            }
            bd.unmake();
            if (stop->load(memory_order_relaxed)) return 0;
            if (sc > best) {
                best = sc; bestMove = m;
                if (sc > alpha) {
                    alpha = sc;
                    pv[ply * MAXPLY + ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; j++) pv[ply * MAXPLY + j] = pv[(ply + 1) * MAXPLY + j];
                    pvLen[ply] = max(ply + 1, pvLen[ply + 1]);
                    if (alpha >= beta) {
                        if (quiet) {
                            if (m != k1) { killers[ply][1] = k1; killers[ply][0] = m; }
                            int& h = hist[side * 4096 + (m & 4095)];
                            h += depth * depth;
                            if (h > 800000) for (int& x : hist) x >>= 1;
                        }
                        break;
                    }
                }
            }
        }
        if (legal == 0) return inCheck ? -MATE + ply : 0;
        int st = best;
        if (st > MATE_BOUND) st += ply; else if (st < -MATE_BOUND) st -= ply;
        tt->store(bd.key, bestMove, st, depth, best >= beta ? LOWER : best > origAlpha ? EXACT : UPPER);
        return best;
    }
    // one aspiration-window iteration at the root
    int rootIteration(int d, int prev) {
        int lo = -INF, hi = INF, delta = 30, sc = 0;
        if (d >= 4) { lo = max(-INF, prev - delta); hi = min(INF, prev + delta); }
        for (;;) {
            sc = negamax(d, lo, hi, 0, false);
            if (stop->load(memory_order_relaxed)) break;
            if (sc <= lo && lo > -INF) { lo = max(-INF, sc - delta); delta *= 2; }
            else if (sc >= hi && hi < INF) { hi = min(INF, sc + delta); delta *= 2; }
            else break;
            if (delta > 600) { lo = -INF; hi = INF; }
        }
        return sc;
    }
};

// Stockfish-style time management: think for about `optimum`, longer while the best move keeps
// changing or the evaluation is falling, shorter once the best move and evaluation have settled;
// never beyond `maximum`.
struct TimeManager {
    double bestMoveChanges = 0;
    int lastBest = 0, stableIters = 0;
    vector<int> scores;
    void reset() { bestMoveChanges = 0; lastBest = 0; stableIters = 0; scores.clear(); }
    // returns true if the search should stop after this iteration
    bool update(int depth, int bestMove, int score, long long elapsed, const Limits& lim, int legalCount) {
        if (bestMove != lastBest && lastBest) bestMoveChanges += 1.0;
        stableIters = bestMove == lastBest ? stableIters + 1 : 0;
        lastBest = bestMove;
        scores.push_back(score);
        bestMoveChanges *= 0.6;  // decay old changes
        if (!lim.optimum) return false;
        if (legalCount == 1 && depth >= 6) return true;
        if (abs(score) > MATE_BOUND && depth > (MATE - abs(score)) + 3) return true;
        if (depth < 5) return false;
        // falling evaluation compared with the previous iterations -> think longer
        double prevAvg = 0; int n = 0;
        for (int i = (int)scores.size() - 4; i < (int)scores.size() - 1; i++) if (i >= 0) { prevAvg += scores[i]; n++; }
        prevAvg = n ? prevAvg / n : score;
        double fallingEval = min(1.6, max(0.6, (100 + 8 * (prevAvg - score)) / 100.0));
        double instability = 1.0 + 1.8 * bestMoveChanges;
        double stability = stableIters >= 6 ? 0.55 : stableIters >= 4 ? 0.7 : stableIters >= 2 ? 0.85 : 1.15;
        double total = lim.optimum * fallingEval * instability * stability;
        total = min(total, (double)lim.maximum * 0.9);
        // the next iteration usually takes about twice as long as everything so far
        return elapsed > total * 0.55;
    }
};

struct Engine {
    TT tt;
    shared_ptr<NNUE> nn;
    int threads = 1;
    vector<unique_ptr<Searcher>> workers;
    atomic<bool> stop{false};
    string fen = START_FEN;
    vector<string> moves;
    mutex outMtx;

    Engine() { tt.resize(64); }
    void say(const string& s) { lock_guard<mutex> g(outMtx); fputs(s.c_str(), stdout); fputc('\n', stdout); fflush(stdout); }
    void ensureWorkers() {
        while ((int)workers.size() < threads) workers.emplace_back(new Searcher());
        workers.resize(threads);
        for (auto& w : workers) { if (w->bd.nn != nn.get() || w->bd.ecKey.empty()) w->bd.setNNUE(nn.get()); w->tt = &tt; w->stop = &stop; }
    }
    static string scoreStr(int sc) {
        if (abs(sc) > MATE_BOUND) { int n = (MATE - abs(sc) + 1) / 2; return "mate " + to_string(sc > 0 ? n : -n); }
        return "cp " + to_string(sc);
    }
    // multi-threaded search from the current position; prints info lines; returns best move
    int go(const Limits& lim, bool printInfo, Info* outInfo = nullptr) {
        ensureWorkers();
        string err;
        for (auto& w : workers) { w->bd.setup(fen, moves, err); w->nodes = 0; w->depthDone = 0; }
        stop = false;
        Searcher& main = *workers[0];
        vector<int> legal = main.bd.legalMoves();
        if (legal.empty()) { if (printInfo) say("info string no legal moves"); return 0; }
        long long t0 = nowMs();
        auto total = [this]() { u64 s = 0; for (auto& w : workers) s += w->nodes.load(memory_order_relaxed); return s; };
        for (auto& w : workers) {
            w->t0 = t0; w->isMain = (w.get() == &main);
            w->hardDeadline = lim.infinite ? 0 : (lim.maximum ? t0 + lim.maximum : 0);
            w->maxNodes = lim.nodes; w->totalNodes = total;
        }
        int maxDepth = lim.depth ? min(lim.depth, MAXPLY - 10) : MAXPLY - 10;
        Info best{0, 0, 0, 0, {legal[0]}};
        TimeManager tm;
        auto helper = [&](Searcher* s, int id) {
            int prev = 0;
            for (int d = 1 + (id & 1); d <= maxDepth && !stop.load(); d++) {
                int sc = s->rootIteration(d, prev);
                if (stop.load()) break;
                prev = sc; s->depthDone = d;
            }
        };
        vector<thread> ths;
        for (int i = 1; i < (int)workers.size(); i++) ths.emplace_back(helper, workers[i].get(), i);
        int prev = 0;
        for (int d = 1; d <= maxDepth; d++) {
            int sc = main.rootIteration(d, prev);
            if (stop.load()) break;
            prev = sc;
            main.depthDone = d;
            best.depth = d; best.score = sc;
            best.pv.assign(main.pv.begin(), main.pv.begin() + main.pvLen[0]);
            if (best.pv.empty()) best.pv = {legal[0]};
            long long el = nowMs() - t0;
            best.nodes = total(); best.ms = el;
            if (printInfo) {
                string s = "info depth " + to_string(d) + " score " + scoreStr(sc) + " nodes " + to_string(best.nodes) +
                           " nps " + to_string(el ? best.nodes * 1000 / el : 0) + " time " + to_string(el) + " pv";
                for (int m : best.pv) s += " " + uci(m);
                say(s);
            }
            if (tm.update(d, best.pv[0], sc, el, lim, (int)legal.size())) break;
            if (lim.nodes && total() >= (u64)lim.nodes) break;
        }
        // in "infinite" mode keep the helpers' state but wait for an external stop
        stop = true;
        for (auto& t : ths) t.join();
        best.nodes = total(); best.ms = nowMs() - t0;
        if (outInfo) *outInfo = best;
        return best.pv[0];
    }
};

// ------------------------------------------------------------------ single-threaded game helpers (datagen, match)
struct GameEngine {
    Searcher s;
    TT tt;
    atomic<bool> stop{false};
    GameEngine(const NNUE* nn, size_t ttMb) { tt.resize(ttMb); s.bd.setNNUE(nn); s.tt = &tt; s.stop = &stop; }
    // search the position currently loaded in s.bd
    Info think(long long nodes, int depth, long long ms) {
        stop = false; s.nodes = 0; s.depthDone = 0; s.isMain = true;
        long long t0 = nowMs();
        s.hardDeadline = ms ? t0 + ms : 0; s.maxNodes = nodes; s.totalNodes = nullptr;
        vector<int> legal = s.bd.legalMoves();
        Info best{0, 0, 0, 0, {legal.empty() ? 0 : legal[0]}};
        if (legal.empty()) return best;
        int prev = 0, maxD = depth ? depth : MAXPLY - 10;
        for (int d = 1; d <= maxD; d++) {
            int sc = s.rootIteration(d, prev);
            if (stop.load()) break;
            prev = sc; s.depthDone = d;
            best.depth = d; best.score = sc;
            best.pv.assign(s.pv.begin(), s.pv.begin() + s.pvLen[0]);
            if (best.pv.empty()) best.pv = {legal[0]};
            if (legal.size() == 1 && d >= 4) break;
            if (abs(sc) > MATE_BOUND && d > (MATE - abs(sc)) + 3) break;
            if (nodes && s.nodes.load() > (u64)nodes / 2) break;
            if (ms && nowMs() - t0 > ms / 2) break;
        }
        best.nodes = s.nodes.load(); best.ms = nowMs() - t0;
        return best;
    }
};

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ULL + 12345) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    int below(int n) { return (int)(next() % (u64)n); }
};

// game status for a position: 0 = ongoing, else 1 (white wins) / -1 / 2 (draw)
int gameStatus(Board& b) {
    vector<int> legal = b.legalMoves();
    if (legal.empty()) return b.inCheck() ? -b.stm : 2;
    if (b.hm >= 100 || b.insufficient() || b.repetitionCount() >= 3) return 2;
    return 0;
}

map<string, string> parseKV(int argc, char** argv, int start) {
    map<string, string> kv;
    for (int i = start; i < argc; i++) {
        string a = argv[i];
        size_t e = a.find('=');
        if (e != string::npos) kv[a.substr(0, e)] = a.substr(e + 1);
    }
    return kv;
}
string get(map<string, string>& kv, const string& k, const string& d) { return kv.count(k) ? kv[k] : d; }

shared_ptr<NNUE> loadNet(const string& path) {
    if (path.empty() || path == "hce") return nullptr;
    auto n = make_shared<NNUE>();
    string err;
    if (!n->load(path, err)) { fprintf(stderr, "error loading %s: %s\n", path.c_str(), err.c_str()); exit(1); }
    return n;
}

int datagen(map<string, string> kv) {
    int games = stoi(get(kv, "games", "100")), threads = stoi(get(kv, "threads", to_string(max(1u, thread::hardware_concurrency()))));
    long long nodes = stoll(get(kv, "nodes", "20000"));
    int depth = stoi(get(kv, "depth", "12"));
    double randomP = stod(get(kv, "random", "0.02"));
    long long seconds = stoll(get(kv, "seconds", "0"));   // stop starting new games after this long
    u64 seed = stoull(get(kv, "seed", to_string(nowMs())));
    string out = get(kv, "out", "data/native.txt");
    auto nn = loadNet(get(kv, "eval", "hce"));
    FILE* fo = fopen(out.c_str(), "a");
    if (!fo) { fprintf(stderr, "cannot open %s\n", out.c_str()); return 1; }
    atomic<int> next{0}, done{0};
    atomic<long long> positions{0};
    mutex mtx;
    long long t0 = nowMs();
    auto worker = [&](int id) {
        auto gep = make_unique<GameEngine>(nn.get(), 8);
        GameEngine& ge = *gep;
        Rng rng(seed * 1000 + id);
        string err;
        while (next.fetch_add(1) < games) {
            if (seconds && nowMs() - t0 > seconds * 1000) break;
            ge.tt.clear(); ge.s.clearHistory();
            Board& b = ge.s.bd;
            b.setup(START_FEN, {}, err);
            vector<string> recs;
            int result = 0, adj = 0, nRandom = 2 + rng.below(9);
            for (int ply = 0; ply < 300; ply++) {
                int st = gameStatus(b);
                if (st) { result = st; break; }
                vector<int> legal = b.legalMoves();
                int m;
                if (ply < nRandom) m = legal[rng.below((int)legal.size())];
                else {
                    int sp0 = b.sp;
                    Info r = ge.think(nodes, depth, 0);
                    (void)sp0;
                    m = r.pv[0];
                    bool quiet = b.b[(m >> 6) & 63] == 0 && !(m >> 12);
                    if (quiet && !b.inCheck() && abs(r.score) < 3000)
                        recs.push_back(b.boardString() + (b.stm == 1 ? " w " : " b ") + to_string(r.score));
                    if (abs(r.score) >= 1200) adj++; else adj = 0;
                    if (adj >= 6) { int winStm = r.score > 0 ? b.stm : -b.stm; result = winStm; break; }
                    if (randomP > 0 && rng.uni() < randomP) m = legal[rng.below((int)legal.size())];
                }
                b.make(m);
            }
            const char* res = result == 1 ? "1" : result == -1 ? "0" : "0.5";
            {
                lock_guard<mutex> g(mtx);
                for (auto& r : recs) fprintf(fo, "%s %s\n", r.c_str(), res);
                fflush(fo);
                positions += (long long)recs.size();
                int d = ++done;
                if (d % 50 == 0 || d == games)
                    printf("game %d/%d  positions %lld  %llds\n", d, games, positions.load(), (nowMs() - t0) / 1000), fflush(stdout);
            }
        }
    };
    vector<thread> ths;
    for (int i = 0; i < threads; i++) ths.emplace_back(worker, i);
    for (auto& t : ths) t.join();
    fclose(fo);
    printf("done %lld positions\n", positions.load());
    return 0;
}

int match(map<string, string> kv) {
    int games = stoi(get(kv, "games", "40")), threads = stoi(get(kv, "threads", to_string(max(1u, thread::hardware_concurrency()))));
    long long nodes = stoll(get(kv, "nodes", "0")), ms = stoll(get(kv, "movetime", "0"));
    if (!nodes && !ms) nodes = 40000;
    u64 seed = stoull(get(kv, "seed", "5"));
    string an = get(kv, "a", "hce"), bn = get(kv, "b", "hce");
    auto na = loadNet(an), nb = loadNet(bn);
    // openings: random 4-8 plies, each played with both colours
    Rng rng(seed);
    vector<vector<string>> openings;
    {
        Board b; b.setNNUE(nullptr); string err;
        while ((int)openings.size() * 2 < games) {
            b.setup(START_FEN, {}, err);
            vector<string> mv;
            int n = 4 + rng.below(5);
            bool ok = true;
            for (int i = 0; i < n; i++) {
                vector<int> l = b.legalMoves();
                if (l.empty()) { ok = false; break; }
                int m = l[rng.below((int)l.size())];
                mv.push_back(uci(m)); b.make(m);
                if (gameStatus(b)) { ok = false; break; }
            }
            if (ok) openings.push_back(mv);
        }
    }
    atomic<int> next{0};
    int w = 0, d = 0, l = 0;
    map<string, int> reasons;
    mutex mtx;
    long long t0 = nowMs();
    auto worker = [&]() {
        auto Ap = make_unique<GameEngine>(na.get(), 4), Bp = make_unique<GameEngine>(nb.get(), 4);
        GameEngine &A = *Ap, &B = *Bp;
        string err;
        int g;
        while ((g = next.fetch_add(1)) < games) {
            bool aWhite = g % 2 == 0;
            vector<string> mv = openings[g / 2];
            A.tt.clear(); B.tt.clear(); A.s.clearHistory(); B.s.clearHistory();
            Board ref; ref.setNNUE(nullptr); ref.setup(START_FEN, mv, err);
            int result = 0, adj = 0;
            string reason = "max plies";
            for (int ply = 0; ply < 250; ply++) {
                int st = gameStatus(ref);
                if (st) {
                    result = st == 2 ? 0 : st;
                    reason = st == 2 ? (ref.legalMoves().empty() ? "stalemate" : ref.insufficient() ? "insufficient material" : ref.hm >= 100 ? "fifty-move rule" : "repetition") : "checkmate";
                    break;
                }
                bool aToMove = (ref.stm == 1) == aWhite;
                GameEngine& e = aToMove ? A : B;
                e.s.bd.setup(START_FEN, mv, err);
                Info r = e.think(nodes, 0, ms);
                if (abs(r.score) >= 1000) adj++; else adj = 0;
                if (adj >= 8) { result = r.score > 0 ? ref.stm : -ref.stm; reason = "adjudicated"; break; }
                mv.push_back(uci(r.pv[0]));
                ref.make(r.pv[0]);
            }
            int ra = aWhite ? result : -result;
            lock_guard<mutex> gd(mtx);
            if (ra > 0) w++; else if (ra < 0) l++; else d++;
            reasons[reason]++;
            int n = w + d + l;
            double sc = (w + d / 2.0) / n;
            double elo = sc <= 0 ? -999 : sc >= 1 ? 999 : -400 * log10(1 / sc - 1);
            if (n % 10 == 0 || n == games) {
                printf("%d games  %s vs %s: +%d =%d -%d  score %.1f%%  Elo %+.0f  %llds  {", n, an.c_str(), bn.c_str(), w, d, l, 100 * sc, elo, (nowMs() - t0) / 1000);
                bool first = true;
                for (auto& kvp : reasons) { printf("%s\"%s\":%d", first ? "" : ",", kvp.first.c_str(), kvp.second); first = false; }
                printf("}\n"); fflush(stdout);
            }
        }
    };
    vector<thread> ths;
    for (int i = 0; i < threads; i++) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
    return 0;
}

u64 perft(Board& b, int d) {
    if (d == 0) return 1;
    int list[MAXMOVES], n = b.gen(list, 0, false);
    u64 c = 0;
    for (int i = 0; i < n; i++) { if (b.make(list[i])) c += perft(b, d - 1); b.unmake(); }
    return c;
}

// ------------------------------------------------------------------ protocol
int uciLoop(Engine& eng) {
    string line;
    thread searchThread;
    auto joinSearch = [&]() { if (searchThread.joinable()) { eng.stop = true; searchThread.join(); } };
    while (getline(cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        istringstream is(line);
        string cmd;
        is >> cmd;
        if (cmd == "uci") {
            eng.say("id name MiniChess6 (alpha-beta + NNUE)");
            eng.say("id author MiniChess6 project");
            eng.say("option name Threads type spin default 1 min 1 max 256");
            eng.say("option name Hash type spin default 64 min 1 max 4096");
            eng.say("option name EvalFile type string default hce");
            eng.say("uciok");
        } else if (cmd == "isready") {
            eng.say("readyok");
        } else if (cmd == "setoption") {
            joinSearch();
            string tok, name, value;
            bool inValue = false;
            while (is >> tok) {
                if (tok == "name") { inValue = false; continue; }
                if (tok == "value") { inValue = true; continue; }
                (inValue ? value : name) += (inValue ? value : name).empty() ? tok : " " + tok;
            }
            if (name == "Threads") eng.threads = max(1, min(256, atoi(value.c_str())));
            else if (name == "Hash") eng.tt.resize(max(1, atoi(value.c_str())));
            else if (name == "EvalFile") {
                if (value == "hce" || value.empty()) eng.nn = nullptr;
                else {
                    auto n = make_shared<NNUE>();
                    string err;
                    if (n->load(value, err)) { eng.nn = n; eng.say("info string loaded " + value + (n->label.empty() ? "" : " (" + n->label + ")")); }
                    else eng.say("info string error: " + err);
                }
                for (auto& w : eng.workers) w->bd.setNNUE(eng.nn.get());
            }
        } else if (cmd == "ucinewgame") {
            joinSearch();
            eng.tt.clear();
            for (auto& w : eng.workers) w->clearHistory();
        } else if (cmd == "position") {
            joinSearch();
            string tok;
            is >> tok;
            eng.moves.clear();
            if (tok == "startpos") { eng.fen = START_FEN; is >> tok; }
            else if (tok == "fen") {
                string f, part;
                while (is >> part && part != "moves") f += (f.empty() ? "" : " ") + part;
                eng.fen = f; tok = part;
            }
            if (tok == "moves") { string m; while (is >> m) eng.moves.push_back(m); }
            Board chk; chk.setNNUE(nullptr);
            string err;
            if (!chk.setup(eng.fen, eng.moves, err)) { eng.say("info string error: " + err); eng.fen = START_FEN; eng.moves.clear(); }
        } else if (cmd == "go") {
            joinSearch();
            Limits lim;
            string tok;
            long long wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 0, movetime = 0, avg = 0;
            while (is >> tok) {
                if (tok == "infinite") lim.infinite = true;
                else if (tok == "depth") is >> lim.depth;
                else if (tok == "nodes") is >> lim.nodes;
                else if (tok == "movetime") is >> movetime;
                else if (tok == "wtime") is >> wtime;
                else if (tok == "btime") is >> btime;
                else if (tok == "winc") is >> winc;
                else if (tok == "binc") is >> binc;
                else if (tok == "movestogo") is >> movestogo;
                else if (tok == "avgtime") is >> avg;   // adaptive: about this many ms, more when unsure
            }
            Board chk; chk.setNNUE(nullptr); string err; chk.setup(eng.fen, eng.moves, err);
            if (movetime) { lim.maximum = movetime; }
            else if (avg) { lim.optimum = avg; lim.maximum = avg * 4; }
            else if (wtime >= 0 || btime >= 0) {
                long long left = chk.stm == 1 ? wtime : btime, inc = chk.stm == 1 ? winc : binc;
                long long mtg = movestogo ? movestogo : 30;
                lim.optimum = max(10LL, left / mtg + inc * 3 / 4);
                lim.maximum = max(10LL, min(left / 3, lim.optimum * 5));
            } else if (!lim.depth && !lim.nodes && !lim.infinite) { lim.optimum = 3000; lim.maximum = 12000; }
            searchThread = thread([&eng, lim]() {
                Info info;
                int m = eng.go(lim, true, &info);
                eng.say("bestmove " + uci(m));
            });
        } else if (cmd == "stop") {
            joinSearch();
        } else if (cmd == "quit") {
            joinSearch();
            break;
        } else if (cmd == "eval") {
            Board b; b.setNNUE(eng.nn.get()); string err;
            b.setup(eng.fen, eng.moves, err);
            eng.say("info string eval " + to_string(b.evaluate()) + " (side to move), hce " + to_string(b.hce()));
        } else if (cmd == "perft") {
            int d = 4; is >> d;
            Board b; b.setNNUE(nullptr); string err;
            b.setup(eng.fen, eng.moves, err);
            long long t = nowMs();
            u64 n = perft(b, d);
            eng.say("info string perft " + to_string(d) + " = " + to_string(n) + " (" + to_string(nowMs() - t) + " ms)");
        } else if (cmd == "d") {
            Board b; b.setNNUE(nullptr); string err;
            b.setup(eng.fen, eng.moves, err);
            string s = b.boardString(), out;
            for (int r = S - 1; r >= 0; r--) { out += to_string(r + 1) + "  "; for (int f = 0; f < S; f++) { out += s[r * S + f]; out += ' '; } out += "\n"; }
            out += "   a b c d e f";
            eng.say(out);
        }
    }
    joinSearch();
    return 0;
}

}  // namespace mc

int main(int argc, char** argv) {
    using namespace mc;
    init_tables();
    setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "datagen") return datagen(parseKV(argc, argv, 2));
    if (cmd == "match") return match(parseKV(argc, argv, 2));
    if (cmd == "perft") {
        Board b; b.setNNUE(nullptr); string err; b.setup(START_FEN, {}, err);
        int d = argc > 2 ? atoi(argv[2]) : 5;
        for (int i = 1; i <= d; i++) printf("perft %d = %llu\n", i, (unsigned long long)perft(b, i));
        return 0;
    }
    if (cmd == "bench") {
        auto kv = parseKV(argc, argv, 2);
        Engine eng;
        eng.nn = loadNet(get(kv, "eval", "hce"));
        eng.threads = stoi(get(kv, "threads", "1"));
        long long ms = stoll(get(kv, "movetime", "3000"));
        const char* fens[] = {START_FEN, "n1qkbn/1pp1pp/p2p2/2P3/PP1PPP/NBQKBN b - - 0 6", "2qk2/1p1bp1/p1n2p/2PP2/PB2P1/2QKB1 w - - 0 15"};
        long long nodes = 0, t = 0;
        for (auto f : fens) {
            eng.fen = f; eng.moves.clear(); eng.tt.clear();
            Limits lim; lim.maximum = ms;
            Info info;
            eng.go(lim, false, &info);
            printf("depth %2d  nodes %10lld  %5lld ms  best %s  score %d\n", info.depth, info.nodes, info.ms, uci(info.pv[0]).c_str(), info.score);
            nodes += info.nodes; t += info.ms;
        }
        printf("total nps %lld (threads %d)\n", t ? nodes * 1000 / t : 0, eng.threads);
        return 0;
    }
    Engine eng;
    if (argc > 1 && cmd.find(".json") != string::npos) eng.nn = loadNet(cmd);
    return uciLoop(eng);
}
