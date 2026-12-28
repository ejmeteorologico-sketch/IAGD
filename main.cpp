#include <Geode/Geode.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/GJGameLevel.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <fmt/format.h>
#include "brain.hpp"

using namespace geode::prelude;

namespace {

struct Session {
    ai::Trainer trainer;
    bool active = false;    // la IA esta jugando
    bool tainted = false;   // se uso IA en este nivel: no guardar nada
    bool ending = false;    // intento terminado, esperando reinicio
    bool ownInput = false;
    bool holding = false;
    bool routeMode = false;
    int tick = 0;
    std::string key;
    std::vector<std::pair<float, GameObject*>> objects;  // ordenados por X inicial
    CCLabelBMFont* label = nullptr;
} S;

int setting(char const* name) {
    return static_cast<int>(Mod::get()->getSettingValue<int64_t>(name));
}

void press(GJBaseGameLayer* layer, bool down) {
    if (down == S.holding) return;
    S.holding = down;
    S.ownInput = true;
    layer->handleButton(down, 1, true);  // boton 1 = saltar
    S.ownInput = false;
}

void save() {
    if (!S.key.empty()) Mod::get()->setSavedValue<std::string>(S.key, S.trainer.save());
}

void updateLabel() {
    if (!S.label) return;
    S.label->setVisible(S.active);
    auto& t = S.trainer;
    std::string text = S.routeMode
        ? fmt::format("IA ruta | intento {} | record {:.1f}s", t.attempts + 1, t.routeBest / 240.f)
        : fmt::format("IA red | gen {} | {}/{} | record {:.1f}s",
              t.generation, t.index + 1, t.pop.size(), t.best.fitness / 240.f);
    S.label->setString(text.c_str());
}

void startAttempt() {
    S.tick = 0;
    S.ending = false;
    S.holding = false;
    if (S.active && S.routeMode) S.trainer.newCandidate();
    updateLabel();
}

void endAttempt(PlayLayer* pl) {
    S.ending = true;
    if (S.routeMode) S.trainer.finishRoute(S.tick);
    else S.trainer.finish(S.tick);
    if (S.trainer.attempts % 20 == 0) save();
    Loader::get()->queueInMainThread([ref = Ref<PlayLayer>(pl)] {
        if (PlayLayer::get() == ref.data()) ref->resetLevel();
    });
}

void collectObjects(GJBaseGameLayer* layer) {
    for (auto obj : CCArrayExt<GameObject*>(layer->m_objects)) {
        if (!obj) continue;
        auto type = obj->m_objectType;
        if (type == GameObjectType::Decoration) continue;
        S.objects.push_back({obj->getPositionX(), obj});
    }
    std::sort(S.objects.begin(), S.objects.end(),
        [](auto& a, auto& b) { return a.first < b.first; });
}

ai::Inputs observe(GJBaseGameLayer* layer) {
    ai::Inputs in{};
    auto p = layer->m_player1;
    float px = p->getPositionX(), py = p->getPositionY();
    float flip = p->m_isUpsideDown ? -1.f : 1.f;
    int i = 0;
    in[i++] = py / 300.f;
    in[i++] = static_cast<float>(p->m_yVelocity) * flip / 15.f;
    in[i++] = p->m_isOnGround;
    in[i++] = p->m_isUpsideDown;
    in[i++] = p->m_isShip || p->m_isSwing;
    in[i++] = p->m_isBall || p->m_isSpider;
    in[i++] = p->m_isBird || p->m_isRobot;
    in[i++] = p->m_isDart;
    in[i++] = p->m_vehicleSize;
    in[i++] = S.holding;

    auto it = std::lower_bound(S.objects.begin(), S.objects.end(), px - 90.f,
        [](auto const& a, float x) { return a.first < x; });
    int found = 0;
    for (; it != S.objects.end() && it->first < px + 600.f && found < ai::OBJS; ++it) {
        auto obj = it->second;
        if (obj->m_isGroupDisabled || obj->m_isNoTouch) continue;
        auto rect = obj->getObjectRect();
        if (rect.getMaxX() < px - 15.f) continue;
        if (std::abs(rect.getMidY() - py) > 300.f) continue;
        auto type = obj->m_objectType;
        bool hazard = type == GameObjectType::Hazard || type == GameObjectType::AnimatedHazard;
        bool solid = type == GameObjectType::Solid || type == GameObjectType::Slope
            || type == GameObjectType::Breakable;
        in[i++] = (rect.getMinX() - px) / 300.f;
        in[i++] = (rect.getMidY() - py) * flip / 150.f;
        in[i++] = rect.size.width / 60.f;
        in[i++] = rect.size.height / 60.f;
        in[i++] = hazard ? 1.f : (solid ? -1.f : 0.f);
        in[i++] = (!hazard && !solid) ? 1.f : 0.f;  // orbes, pads, portales
        found++;
    }
    return in;
}

// Registro propio de la IA (solo se guarda dentro del mod)
void addTrophy(GJGameLevel* level) {
    auto list = Mod::get()->getSavedValue<std::string>("logros");
    std::string name = level->m_levelName;
    if (list.find("- " + name + " (") != std::string::npos) return;
    list += fmt::format("- {} ({} intentos)\n", name, S.trainer.attempts + 1);
    Mod::get()->setSavedValue<std::string>("logros", list);
}

void toggleAI() {
    auto pl = PlayLayer::get();
    if (!pl) return;
    if (pl->m_isPlatformer) {
        Notification::create("La IA no admite niveles de plataforma", NotificationIcon::Error)->show();
        return;
    }
    S.active = !S.active;
    if (S.active) {
        S.tainted = true;
        S.routeMode = Mod::get()->getSettingValue<std::string>("modo") == "ruta";
        S.trainer.init(setting("poblacion"));
        S.trainer.rate = setting("mutacion") / 100.f;
    } else {
        press(pl, false);
        save();
    }
}

}  // namespace

class $modify(GJBaseGameLayer) {
    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        auto pl = PlayLayer::get();
        if (S.active && !S.ending && pl && static_cast<GJBaseGameLayer*>(pl) == this && m_player1) {
            if (S.objects.empty()) collectObjects(this);
            // en modo ruta se juega con precision de 1 tick
            if (S.routeMode || S.tick % setting("decision") == 0) {
                bool down = S.routeMode
                    ? S.trainer.routeHold(S.tick)
                    : S.trainer.current().decide(observe(this));
                press(this, down);
            }
            S.tick++;
        }
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    // Ignora los toques del jugador mientras juega la IA
    void handleButton(bool down, int button, bool isPlayer1) {
        if (S.active && down && !S.ownInput && PlayLayer::get()) return;
        GJBaseGameLayer::handleButton(down, button, isPlayer1);
    }
};

class $modify(AIPlayLayer, PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        S = Session{};
        if (!PlayLayer::init(level, dontCreateObjects)) return false;
        int id = level->m_levelID.value();
        S.key = id > 0 ? fmt::format("nivel-{}", id)
                       : fmt::format("local-{}", std::string(level->m_levelName));
        auto saved = Mod::get()->getSavedValue<std::string>(S.key);
        if (!saved.empty()) S.trainer.load(saved);

        auto win = CCDirector::get()->getWinSize();
        S.label = CCLabelBMFont::create("", "bigFont.fnt");
        S.label->setScale(0.35f);
        S.label->setOpacity(180);
        S.label->setPosition({win.width / 2, win.height - 22.f});
        S.label->setVisible(false);
        this->addChild(S.label, 1000);
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        startAttempt();
        if (S.active) CCDirector::get()->getScheduler()->setTimeScale(setting("velocidad"));
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        // el primer "choque" del juego es su anti-trampas: hay que dejarlo pasar
        if (!S.active || object == m_anticheatSpike) {
            PlayLayer::destroyPlayer(player, object);
            return;
        }
        if (!S.ending) endAttempt(this);
    }

    void levelComplete() {
        if (!S.tainted) {
            PlayLayer::levelComplete();
            return;
        }
        if (S.active && !S.ending) {
            Notification::create("La IA completo el nivel!", NotificationIcon::Success)->show();
            addTrophy(m_level);
            endAttempt(this);
            save();
        }
    }

    void onQuit() {
        if (S.tainted) save();
        CCDirector::get()->getScheduler()->setTimeScale(1.f);
        S.active = false;
        S.objects.clear();
        S.label = nullptr;
        S.key.clear();
        PlayLayer::onQuit();
        S.tainted = false;
    }
};

// No guardar porcentajes conseguidos con ayuda de la IA
class $modify(GJGameLevel) {
    void savePercentage(int percent, bool isPracticeMode, int clicks, int attempts, bool isChkValid) {
        if (S.tainted) return;
        GJGameLevel::savePercentage(percent, isPracticeMode, clicks, attempts, isChkValid);
    }
};

// Boton en el menu de pausa (sirve con raton y con pantalla tactil)
class $modify(AIPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();
        CCDirector::get()->getScheduler()->setTimeScale(1.f);

        auto menu = CCMenu::create();
        auto sprite = ButtonSprite::create(S.active ? "Parar IA" : "Entrenar IA");
        sprite->setScale(0.6f);
        auto button = CCMenuItemSpriteExtra::create(
            sprite, this, menu_selector(AIPauseLayer::onAI));
        menu->addChild(button);
        menu->setPosition({65.f, 25.f});
        auto trophySprite = ButtonSprite::create("Logros IA");
        trophySprite->setScale(0.6f);
        auto trophies = CCMenuItemSpriteExtra::create(
            trophySprite, this, menu_selector(AIPauseLayer::onTrophies));
        trophies->setPositionY(30.f);
        menu->addChild(trophies);
        this->addChild(menu, 100);
    }

    void onTrophies(CCObject*) {
        auto list = Mod::get()->getSavedValue<std::string>("logros");
        if (list.empty()) list = "Todavia no completo ningun nivel.";
        FLAlertLayer::create("Logros IA", list, "OK")->show();
    }

    void onAI(CCObject*) {
        toggleAI();
        this->onResume(nullptr);
        if (auto pl = PlayLayer::get()) pl->resetLevel();
    }

    void onResume(CCObject* sender) {
        PauseLayer::onResume(sender);
        if (S.active) CCDirector::get()->getScheduler()->setTimeScale(setting("velocidad"));
    }
};
