// IA pura (sin dependencias del juego): red neuronal + algoritmo genetico, y modo "ruta".
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ai {

constexpr int OBJS = 6;              // objetos cercanos que "ve"
constexpr int INPUTS = 10 + OBJS * 6; // entradas (IN esta reservado en Windows)
constexpr int HID = 24;              // neuronas ocultas
constexpr int WEIGHTS = (INPUTS + 1) * HID + (HID + 1);
using Inputs = std::array<float, INPUTS>;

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
            for (int j = 0; j < INPUTS; j++) s += w[k++] * in[j];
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
    int stuck = 0;   // intentos sin mejorar
    int stale = 0;   // generaciones sin mejorar (modo red)
    int staleBest = 0;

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
        // si se estanca, muta mas
        if (best.fitness > staleBest) { staleBest = best.fitness; stale = 0; }
        else stale++;
        if (stale > 15) {
            for (size_t i = next.size() / 2; i < next.size(); i++)
                for (auto& x : next[i].w) if (unit() < rate) x += gauss(1.2f);
        }
        pop = std::move(next);
        index = 0;
        generation++;
    }

    // --- modo ruta ---
    static int between(int a, int b) { return a + (int)(unit() * (b - a + 1)) % (b - a + 1); }

    // Busqueda con precision de 1 tick. Si se atasca, retrocede cada vez mas.
    void newCandidate() {
        static constexpr int windows[] = {60, 120, 240, 480, 960, 1920};
        int window = windows[(stuck / 80) % 6];
        if (unit() < 0.2f) window = windows[between(0, 5)];
        int from = std::max(0, routeBest - between(window / 4, window));
        float kind = unit();
        candidate = route;
        auto first = std::lower_bound(candidate.begin(), candidate.end(), from);

        if (kind < 0.3f && first != candidate.end()) {
            // ajuste fino: mueve 1 a 3 clics unos pocos ticks (saltos triples)
            int count = (int)(candidate.end() - first), start = (int)(first - candidate.begin());
            for (int i = between(1, 3); i > 0; i--)
                candidate[start + between(0, count - 1)] += between(-6, 6);
        } else {
            candidate.erase(first, candidate.end());
            int t = from, end = routeBest + 240;
            if (candidate.size() % 2 == 1) candidate.push_back(t += between(1, 20));
            if (kind < 0.65f) {
                // saltos sueltos (cubo, orbes)
                while (t < end) {
                    candidate.push_back(t += between(1, 100));
                    candidate.push_back(t += between(1, 30));
                }
            } else {
                // pulsos regulares (vuelo recto, wave, ovni)
                int hold = between(1, 24), rest = between(1, 24);
                while (t < end) {
                    candidate.push_back(t += std::max(1, rest + between(-1, 1)));
                    candidate.push_back(t += std::max(1, hold + between(-1, 1)));
                    if (unit() < 0.03f) { hold = between(1, 24); rest = between(1, 24); }
                }
            }
        }
        std::sort(candidate.begin(), candidate.end());
    }
    bool routeHold(int tick) const {
        auto n = std::upper_bound(candidate.begin(), candidate.end(), tick) - candidate.begin();
        return n % 2 == 1;
    }
    void finishRoute(int fitness) {
        attempts++;
        stuck = fitness > routeBest ? 0 : stuck + 1;
        if (fitness >= routeBest) { routeBest = fitness; route = candidate; }
    }

    // --- guardado ---
    std::string save() const {
        std::ostringstream o;
        o << 2 << ' ' << generation << ' ' << attempts << ' ' << best.fitness << ' ' << routeBest << ' ' << WEIGHTS;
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
        if (!i || version != 2 || count != WEIGHTS) return false;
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
