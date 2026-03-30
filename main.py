import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser(description='Прототип детекции уборки столиков')
    parser.add_argument('--video', type=str, required=True, help='Путь к видео файлу')
    args = parser.parse_args()

    # Загрузка модели YOLOv8n (скачается автоматически при первом запуске)
    print("Загрузка YOLOv8n...")
    model = YOLO('yolov8n.pt')

    # Открываем видео
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Ошибка открытия видео!")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Первый кадр — выбираем столик
    ret, first_frame = cap.read()
    if not ret:
        print("Не удалось прочитать видео")
        return

    print("Выделите прямоугольник вокруг столика и нажмите ENTER/Space")
    roi = cv2.selectROI("Выберите зону столика", first_frame, False)
    cv2.destroyAllWindows()

    if roi == (0, 0, 0, 0):
        print("ROI не выбран")
        return

    x, y, w, h = map(int, roi)
    print(f"Выбрана зона столика: x={x}, y={y}, w={w}, h={h}")

    # Возвращаем видео в начало
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Writer для output.mp4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, fps, (width, height))

    # Переменные состояния
    current_state = "empty"
    stability_counter = 0
    STABILITY_THRESHOLD = 8          # сколько кадров подряд нужно для смены состояния
    events = []
    empty_times = []                 # моменты, когда стол стал пустым
    approach_delays = []

    frame_num = 0

    print("Обработка видео началась...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        current_time_sec = frame_num / fps

        # YOLO детекция (только люди)
        results = model(frame, verbose=False, conf=0.4)

        person_in_zone = False
        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls) == 0:                    # class 0 = person
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Центр человека внутри зоны столика?
                    if (x <= center_x <= x + w) and (y <= center_y <= y + h):
                        person_in_zone = True
                        break
            if person_in_zone:
                break

        new_state = "occupied" if person_in_zone else "empty"

        # Debounce — защита от мерцания
        if new_state == current_state:
            stability_counter = 0
        else:
            stability_counter += 1
            if stability_counter >= STABILITY_THRESHOLD:
                # Состояние стабильно изменилось
                event_time = current_time_sec

                if new_state == "occupied" and current_state == "empty":
                    # ПОДХОД К СТОЛУ
                    if empty_times:
                        delay = event_time - empty_times[-1]
                        approach_delays.append(delay)
                        print(f"[{event_time:.1f}s] Подход к столу (+{delay:.1f} сек после ухода)")

                elif new_state == "empty" and current_state == "occupied":
                    # УХОД ГОСТЯ (стол пустой)
                    empty_times.append(event_time)
                    print(f"[{event_time:.1f}s] Стол стал пустым")

                events.append({
                    'frame': frame_num,
                    'time_sec': round(event_time, 2),
                    'event': 'approach' if new_state == "occupied" else 'leave',
                    'state': new_state
                })

                current_state = new_state
                stability_counter = 0

        # Визуализация
        color = (0, 255, 0) if current_state == "empty" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 4)
        
        status_text = "ПУСТО" if current_state == "empty" else "ЗАНЯТО"
        cv2.putText(frame, status_text, (x, y - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        # Записываем кадр
        out.write(frame)

    cap.release()
    out.release()

    # === Аналитика ===
    df = pd.DataFrame(events)
    df.to_csv('events_log.csv', index=False)

    if approach_delays:
        avg_delay = np.mean(approach_delays)
        print(f"\n=== РЕЗУЛЬТАТ ===")
        print(f"Среднее время между уходом гостя и подходом следующего человека: {avg_delay:.1f} секунд")
        print(f"Всего посчитано интервалов: {len(approach_delays)}")
    else:
        print("\nНедостаточно переходов для расчёта средней задержки.")

    print("\nГотово!")
    print("→ output.mp4 — видео с визуализацией")
    print("→ events_log.csv — полный лог событий")

if __name__ == "__main__":
    main()