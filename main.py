import yaml
import threading
import sys
import asyncio
import os
import argparse

from modules.window_controller import WindowController


def main():
    brain = Brain()
    hands = Hands()
    awareness = Awareness()
    print("Jarvis (single-node) running...")

    while True:
        intent = awareness.listen()

        if not intent:
            time.sleep(0.5)
            continue

        plan = brain.create_plan(intent)
        awareness.speak(plan['summary'])
        approval = awareness.listen_confirmation()

        if approval:
            awareness.speak(plan['summary'])
            hands.execute(plan)
        else:
            awareness.speak("Plan cancelled.")


if __name__ == "__main__":
    if args.no_gui:
        asyncio.run(run_text_only(config))
    else:
        from PyQt5.QtWidgets import QApplication
        from modules.face import FaceController

        app_id = config.get("personalize", {}).get("ai_assistant_name", "atlas").lower()
        os.environ["QT_WAYLAND_APPID"] = f"{app_id}.assistant"

        qt_app = QApplication(sys.argv)
        qt_app.setStyle("Fusion")

        face = FaceController(config)
        face.show()

        thread = threading.Thread(target=run_async, args=(face, config), daemon=True)
        thread.start()

        sys.exit(qt_app.exec_())
