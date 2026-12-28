// IA pura (sin dependencias del juego): red neuronal + algoritmo genetico, y modo "ruta".
#pragma once
#undef IN
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ai {

constexpr int OBJS = 6;              // objetos cercanos que "ve"
constexpr int IN = 9 + OBJS * 6;     // entradas
constexpr int HID = 16;              // neuronas ocultas
constexpr int WEIGHTS = (IN + 1) * HID + (HID + 1);
using Inputs = std::array<float, IN>;

inline std::mt19937& rng() { static std::mt19937 r{std::random_device{}()}; return r; }
inline float unit() { return std::uniform_real_distribution<float>(0.f, 1.f)(rng()); }
inline float gauss(float s) { return std::normal_distribution<float>(0.f, s)(rng()); }

struct Genome {
    std::vector<float> w = std::vector<float>(WEIGHTS, 0.f);
    int fitness = 0;

    static Genome random() {
        Genome g;
        for (auto& x : g.w) x = gauss(0.7f);
        return g;
    }
    bool decide(Inputs const& in) const {
        int k = 0;
        float h[HID];
        for (int i = 0; i < HID; i++) {
            float s = w[k++];
            for (int j = 0; j < IN; j++) s += w[k++] * in[j];
            h[i] = std::tanh(s);
        }
        float out = w[k++];
        for (int i = 0; i < HID; i++) out += w[k++] * h[i];
        return out > 0.f;
    }
};

struct Trainer {
    // modo red
    std::vector<Genome> pop;
    Genome best;
    int index = 0, generation = 1;
    float rate = 0.1f;
    // modo ruta: ticks en los que se cambia entre pulsar y soltar
    std::vector<int> route, candidate;
    int routeBest = 0, attempts = 0;

    void init(int size) {
        while ((int)pop.size() < size) pop.push_back(Genome::random());
        pop.resize(size);
        if (index >= size) index = 0;
    }
    Genome& current() { return pop[index]; }

    void finish(int fitness) {
        attempts++;
        current().fitness = fitness;
        if (fitness > best.fitness) best = current();
        if (++index >= (int)pop.size()) evolve();
    }

    void evolve() {
        std::stable_sort(pop.begin(), pop.end(), [](auto& a, auto& b) { return a.fitness > b.fitness; });
        int n = (int)pop.size(), elite = std::max(2, n / 10);
        auto pick = [&]() -> Genome const& {   // torneo de 4
            int b = (int)(unit() * n) % n;
            for (int i = 0; i < 3; i++) b = std::min(b, (int)(unit() * n) % n);
            return pop[b];
        };
        std::vector<Genome> next(pop.begin(), pop.begin() + elite);
        next[0] = best;
        while ((int)next.size() < n - n / 10) {
            Genome const& a = pick();
            Genome const& b = pick();
            Genome c = a;
            for (int i = 0; i < WEIGHTS; i++) {
                if (unit() < 0.5f) c.w[i] = b.w[i];
                if (unit() < rate) c.w[i] += gauss(0.5f);
            }
            next.push_back(std::move(c));
        }
        while ((int)next.size() < n) next.push_back(Genome::random());
        pop = std::move(next);
        index = 0;
        generation++;
    }

    // --- modo ruta ---
    void newCandidate(int decisionTicks) {
        candidate = route;
        // cambia los clics cerca del punto donde murio el mejor intento
        int window = unit() < 0.85f ? 240 : 1200;
        int from = std::max(0, routeBest - window);
        candidate.erase(std::remove_if(candidate.begin(), candidate.end(),
            [&](int t) { return t >= from && unit() < 0.5f; }), candidate.end());
        int span = std::max(1, routeBest - from + decisionTicks);
        int adds = 1 + (int)(unit() * 3);
        for (int i = 0; i < adds; i++) {
            int t = from + (int)(unit() * span);
            candidate.push_back(t);
            if (unit() < 0.7f) candidate.push_back(t + 4 + (int)(unit() * 60));
        }
        std::sort(candidate.begin(), candidate.end());
    }
    bool routeHold(int tick) const {
        auto n = std::upper_bound(candidate.begin(), candidate.end(), tick) - candidate.begin();
        return n % 2 == 1;
    }
    void finishRoute(int fitness) {
        attempts++;
        if (fitness >= routeBest) { routeBest = fitness; route = candidate; }
    }

    // --- guardado ---
    std::string save() const {
        std::ostringstream o;
        o << 1 << ' ' << generation << ' ' << attempts << ' ' << best.fitness << ' ' << routeBest << ' ' << WEIGHTS;
        for (float x : best.w) o << ' ' << x;
        o << ' ' << route.size();
        for (int t : route) o << ' ' << t;
        return o.str();
    }
    bool load(std::string const& s) {
        std::istringstream i(s);
        int version = 0, count = 0;
        Trainer t;
        i >> version >> t.generation >> t.attempts >> t.best.fitness >> t.routeBest >> count;
        if (!i || version != 1 || count != WEIGHTS) return false;
        for (auto& x : t.best.w) i >> x;
        size_t n = 0;
        i >> n;
        if (!i || n > 200000) return false;
        t.route.resize(n);
        for (auto& v : t.route) i >> v;
        if (!i) return false;
        // la poblacion nueva nace a partir del mejor cerebro guardado
        if (t.best.fitness > 0) {
            t.pop.push_back(t.best);
            for (int k = 0; k < 9; k++) {
                Genome g = t.best;
                for (auto& x : g.w) if (unit() < 0.1f) x += gauss(0.3f);
                t.pop.push_back(g);
            }
        }
        t.candidate = t.route;
        *this = std::move(t);
        return true;
    }
};

}
