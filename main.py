"""APEX PSL — Telegram demo bot.

This bot provides technical photo-quality checks and a neutral face-landmark
visualization. It does NOT rate attractiveness, estimate PSL, or judge people.
User photos are processed in memory and are not written to disk.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ------------------------------ Configuration ------------------------------

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024  # 12 MB
MAX_IMAGE_SIDE = 1600
MAX_IMAGE_PIXELS = 20_000_000
INITIAL_DEMO_CREDITS = 3

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/"
    "resolve/main/face_landmarker.task"
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("apex_psl")
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

MODE_LABELS = {
    "front": "АНФАС",
    "side": "ПРОФИЛЬ",
    "threequarter": "РАКУРС 3/4",
    "facemap": "FACE MAP",
}

# ------------------------------- Menu screens -------------------------------


def home_keyboard(page: int = 0) -> InlineKeyboardMarkup:
    """Two menu pages navigated with arrows (Telegram bot chats do not swipe)."""
    if page == 0:
        rows = [
            [InlineKeyboardButton("✦ Анализ фото", callback_data="screen:analysis")],
            [InlineKeyboardButton("⚔ Photo Battle", callback_data="screen:battle")],
            [InlineKeyboardButton("◉ Мой профиль", callback_data="screen:profile")],
            [
                InlineKeyboardButton("1 / 2", callback_data="noop"),
                InlineKeyboardButton("Вперёд  ›", callback_data="page:1"),
            ],
        ]
    else:
        rows = [
            [InlineKeyboardButton("⌘ О проекте", callback_data="screen:about")],
            [InlineKeyboardButton("♢ Конфиденциальность", callback_data="screen:privacy")],
            [InlineKeyboardButton("Удалить мои данные", callback_data="screen:delete")],
            [
                InlineKeyboardButton("‹  Назад", callback_data="page:0"),
                InlineKeyboardButton("2 / 2", callback_data="noop"),
            ],
        ]
    return InlineKeyboardMarkup(rows)


def analysis_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Анфас", callback_data="mode:front"),
                InlineKeyboardButton("Профиль", callback_data="mode:side"),
            ],
            [InlineKeyboardButton("Ракурс 3/4", callback_data="mode:threequarter")],
            [InlineKeyboardButton("Face Map · все ориентиры", callback_data="mode:facemap")],
            [InlineKeyboardButton("‹ В главное меню", callback_data="page:0")],
        ]
    )


def back_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("‹ В главное меню", callback_data="page:0")]]
    )


def consent_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Понятно, продолжить", callback_data="consent:yes")]]
    )


def delete_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("Да, очистить данные", callback_data="delete:yes")],
            [InlineKeyboardButton("Отмена", callback_data="page:1")],
        ]
    )


async def show_home(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    page: int = 0,
    edit: bool = False,
) -> None:
    context.user_data.setdefault("credits", INITIAL_DEMO_CREDITS)
    context.user_data.setdefault("analyses", 0)
    text = (
        "✦ A P E X   P S L ✦\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "FACE TECHNOLOGY · PHOTO LAB\n\n"
        "Технический анализ снимков и визуализация лицевых ориентиров.\n"
        "Выбери раздел ниже.\n\n"
        f"Демо-кредиты: {context.user_data['credits']}"
    )
    if edit and update.callback_query:
        await update.callback_query.edit_message_text(
            text, reply_markup=home_keyboard(page)
        )
    else:
        await update.effective_message.reply_text(
            text, reply_markup=home_keyboard(page)
        )


# ------------------------------- Photo tools --------------------------------


def ensure_model() -> None:
    """Download the public MediaPipe model once; this is not a user photo."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".task.download")
    request = urllib.request.Request(
        MODEL_URL, headers={"User-Agent": "APEX-PSL-demo/1.0"}
    )
    logger.info("Downloading face-landmarker model")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary_path.open("wb") as destination:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
        if temporary_path.stat().st_size <= 100_000:
            raise RuntimeError("Downloaded model file is unexpectedly small")
        temporary_path.replace(MODEL_PATH)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def decode_image(raw: bytes) -> Image.Image:
    if not raw:
        raise ValueError("Файл пустой.")
    if len(raw) > MAX_DOWNLOAD_BYTES:
        raise ValueError("Файл слишком большой. Отправь фото размером до 12 МБ.")
    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Слишком большое разрешение. Отправь фото поменьше.")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        return image
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Не получилось открыть фото. Попробуй отправить его как изображение.") from exc


def measure_photo_quality(image: Image.Image) -> dict[str, float | int | str]:
    """Simple technical indicators; these are not ratings of a person's face."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    dx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    dy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    edge_detail = float((dx + dy) / 2.0)

    if brightness < 65:
        lighting = "тёмное освещение"
    elif brightness > 200:
        lighting = "очень яркое освещение"
    else:
        lighting = "средний уровень яркости"

    if edge_detail < 5:
        detail = "мало выраженных деталей"
    elif edge_detail < 12:
        detail = "умеренная детализация"
    else:
        detail = "выраженные перепады деталей"

    if contrast < 28:
        contrast_label = "низкий контраст"
    elif contrast > 65:
        contrast_label = "высокий контраст"
    else:
        contrast_label = "средний контраст"

    return {
        "width": image.width,
        "height": image.height,
        "brightness": brightness,
        "contrast": contrast,
        "edge_detail": edge_detail,
        "lighting_label": lighting,
        "detail_label": detail,
        "contrast_label": contrast_label,
    }


def detect_and_draw_face(image: Image.Image) -> tuple[bytes, int, dict[str, Any]]:
    """Return annotated JPEG bytes, number of landmarks, and photo metrics."""
    ensure_model()
    rgb = np.asarray(image, dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    annotated = rgb.copy()
    point_count = 0
    if result.face_landmarks:
        landmarks = result.face_landmarks[0]
        point_count = len(landmarks)

        # MediaPipe's official mesh and contour connections.
        from mediapipe.tasks.python.vision import drawing_styles, drawing_utils

        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style(),
        )
        drawing_utils.draw_landmarks(
            image=annotated,
            landmark_list=landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style(),
        )

        # Add visible cyan dots for every detected landmark.
        marked = Image.fromarray(annotated)
        draw = ImageDraw.Draw(marked)
        width, height = marked.size
        for point in landmarks:
            x = int(point.x * width)
            y = int(point.y * height)
            radius = 2
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=(95, 220, 255),
                outline=(30, 70, 160),
            )
        annotated = np.asarray(marked, dtype=np.uint8)

    output = io.BytesIO()
    Image.fromarray(annotated).save(output, format="JPEG", quality=90, optimize=True)
    return output.getvalue(), point_count, measure_photo_quality(image)


def compare_quality(a: dict[str, Any], b: dict[str, Any]) -> str:
    """Compare only technical properties of two photos, never the people."""
    lines = ["⚔ PHOTO BATTLE · ТЕХНИЧЕСКОЕ СРАВНЕНИЕ", "━━━━━━━━━━━━━━━━━━"]
    lines.append(f"Фото A: {a['width']}×{a['height']} px · {a['lighting_label']} · {a['detail_label']}")
    lines.append(f"Фото B: {b['width']}×{b['height']} px · {b['lighting_label']} · {b['detail_label']}")

    delta_detail = float(a["edge_detail"]) - float(b["edge_detail"])
    if abs(delta_detail) < 1.0:
        lines.append("Детализация кадров по этому индикатору близка.")
    elif delta_detail > 0:
        lines.append("У фото A выше показатель локальной детализации.")
    else:
        lines.append("У фото B выше показатель локальной детализации.")

    delta_brightness_a = abs(float(a["brightness"]) - 128.0)
    delta_brightness_b = abs(float(b["brightness"]) - 128.0)
    if abs(delta_brightness_a - delta_brightness_b) < 5:
        lines.append("Средняя яркость кадров близка.")
    elif delta_brightness_a < delta_brightness_b:
        lines.append("Яркость фото A ближе к середине шкалы.")
    else:
        lines.append("Яркость фото B ближе к середине шкалы.")

    lines.append("\nЭто сравнение качества изображений, а не внешности людей.")
    return "\n".join(lines)


def format_photo_report(
    mode: str,
    point_count: int,
    metrics: dict[str, Any],
) -> str:
    mode_label = MODE_LABELS.get(mode, "FACE MAP")
    lines = [
        f"✦ APEX PSL · {mode_label}",
        "━━━━━━━━━━━━━━━━━━",
        "ТЕХНИЧЕСКИЙ ОТЧЁТ",
        f"Разрешение: {metrics['width']} × {metrics['height']} px",
        f"Освещение: {metrics['lighting_label']}",
        f"Детализация: {metrics['detail_label']}",
        f"Контраст: {metrics['contrast_label']}",
    ]
    if point_count:
        lines.append(f"Найдено лицевых ориентиров: {point_count}")
    else:
        lines.append("Лицо не обнаружено — попробуй другое фото.")
    lines.extend(
        [
            "\nВыбранный ракурс не подтверждается автоматически.",
            "Показатели описывают снимок, а не привлекательность человека.",
        ]
    )
    return "\n".join(lines)


# -------------------------------- Handlers -----------------------------------


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data.setdefault("credits", INITIAL_DEMO_CREDITS)
    context.user_data.setdefault("analyses", 0)
    if context.user_data.get("consent"):
        await show_home(update, context, 0)
        return

    await update.effective_message.reply_text(
        "✦ A P E X   P S L ✦\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "Перед началом прочитай правила обработки фото.\n\n"
        "• Фото обрабатывается в оперативной памяти бота.\n"
        "• Бот не сохраняет присланные фотографии в свою базу или на диск.\n"
        "• Для Face Map используется модель компьютерного зрения.\n"
        "• Исходное сообщение с фото остаётся в твоём Telegram-чате, пока ты сам его не удалишь.\n"
        "• Не отправляй чужие фото без разрешения человека.\n\n"
        "Нажимая кнопку ниже, ты подтверждаешь, что прочитал эти условия и согласен отправить фото на временную обработку.",
        reply_markup=consent_keyboard(),
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Команды APEX PSL:\n"
        "/start — открыть меню\n"
        "/privacy — правила обработки фотографий\n"
        "/delete_data — очистить данные текущего сеанса\n\n"
        "Для анализа выбери режим в меню и отправь фотографию как обычное фото."
    )


async def privacy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "♢ КОНФИДЕНЦИАЛЬНОСТЬ\n\n"
        "Бот обрабатывает фото в оперативной памяти и не записывает исходные фотографии на диск. "
        "Для анализа на сервере хранится только файл модели MediaPipe, а не пользовательские фото.\n\n"
        "Telegram сохраняет отправленное сообщение в самом чате. Бот не может гарантированно удалить "
        "сообщение, отправленное самим пользователем: при необходимости удали его в Telegram.\n\n"
        "Команда /delete_data очищает данные текущего сеанса, которые бот держит в памяти."
    )


async def delete_data_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Очистить демо-кредиты, счётчик анализов и состояние текущего сеанса?",
        reply_markup=delete_keyboard(),
    )


async def buttons(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    data = query.data or ""

    if data == "noop":
        return

    if data == "consent:yes":
        context.user_data["consent"] = True
        context.user_data.setdefault("credits", INITIAL_DEMO_CREDITS)
        context.user_data.setdefault("analyses", 0)
        await query.edit_message_text(
            "Согласие принято. Добро пожаловать в APEX PSL.",
            reply_markup=home_keyboard(0),
        )
        return

    if data.startswith("page:"):
        page = int(data.split(":", 1)[1])
        await show_home(update, context, page, edit=True)
        return

    if data == "screen:analysis":
        await query.edit_message_text(
            "✦ ВЫБЕРИ РЕЖИМ\n\n"
            "Отправь фото после выбора режима. Ракурс выбирается вручную.",
            reply_markup=analysis_keyboard(),
        )
        return

    if data == "screen:battle":
        if not context.user_data.get("consent"):
            await query.edit_message_text("Сначала отправь /start и прочитай условия обработки фото.")
            return
        if context.user_data.get("credits", 0) < 1:
            await query.edit_message_text("Демо-кредиты закончились. В этой версии реальные платежи не подключены.", reply_markup=back_keyboard())
            return
        context.user_data["mode"] = "battle"
        context.user_data.pop("battle_first_metrics", None)
        await query.edit_message_text(
            "⚔ PHOTO BATTLE\n\n"
            "Отправь первое фото (A), затем второе (B).\n"
            "Будет сравниваться только техническое качество снимков, не внешность людей.",
            reply_markup=back_keyboard(),
        )
        return

    if data == "screen:profile":
        credits = context.user_data.get("credits", INITIAL_DEMO_CREDITS)
        analyses = context.user_data.get("analyses", 0)
        await query.edit_message_text(
            "◉ МОЙ ПРОФИЛЬ\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"Демо-кредиты: {credits}\n"
            f"Анализов за этот сеанс: {analyses}\n\n"
            "Это временный демо-профиль: данные сбрасываются при перезапуске бота.",
            reply_markup=back_keyboard(),
        )
        return

    if data == "screen:about":
        await query.edit_message_text(
            "⌘ APEX PSL\n\n"
            "Демо-проект компьютерного зрения.\n"
            "Функции: анфас, профиль, ракурс 3/4, Face Map и техническое сравнение фото.\n\n"
            "Бот не выставляет оценки привлекательности и не делает выводы о ценности человека.",
            reply_markup=back_keyboard(),
        )
        return

    if data == "screen:privacy":
        await query.edit_message_text(
            "♢ КОНФИДЕНЦИАЛЬНОСТЬ\n\n"
            "Фото временно обрабатывается в памяти бота и не сохраняется как файл на сервере. "
            "Сообщение с фото остаётся в Telegram-чате до его удаления пользователем.\n\n"
            "Команда /delete_data очищает данные сеанса.",
            reply_markup=back_keyboard(),
        )
        return

    if data == "screen:delete":
        await query.edit_message_text(
            "Очистить данные текущего сеанса?\n"
            "Это сбросит демо-кредиты, счётчик и незавершённое сравнение.",
            reply_markup=delete_keyboard(),
        )
        return

    if data == "delete:yes":
        context.user_data.clear()
        await query.edit_message_text(
            "Данные текущего сеанса очищены. Чтобы начать снова, отправь /start.",
        )
        return

    if data.startswith("mode:"):
        if not context.user_data.get("consent"):
            await query.edit_message_text("Сначала отправь /start и прочитай условия обработки фото.")
            return
        if context.user_data.get("credits", INITIAL_DEMO_CREDITS) < 1:
            await query.edit_message_text(
                "Демо-кредиты закончились. Реальные платежи в этой версии не подключены.",
                reply_markup=back_keyboard(),
            )
            return
        mode = data.split(":", 1)[1]
        context.user_data["mode"] = mode
        await query.edit_message_text(
            f"✦ РЕЖИМ: {MODE_LABELS[mode]}\n\n"
            "Теперь отправь одно фото как обычное изображение.\n"
            "Не отправляй чужие фотографии без разрешения.",
            reply_markup=back_keyboard(),
        )
        return


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if not context.user_data.get("consent"):
        await message.reply_text("Сначала отправь /start и прочитай условия обработки фото.")
        return

    mode = context.user_data.get("mode")
    if not mode:
        await message.reply_text("Сначала выбери режим в меню: /start")
        return

    if context.user_data.get("credits", INITIAL_DEMO_CREDITS) < 1:
        await message.reply_text("Демо-кредиты закончились. В этой версии платежи не подключены.")
        context.user_data.pop("mode", None)
        return

    photo = message.photo[-1]
    if photo.file_size and photo.file_size > MAX_DOWNLOAD_BYTES:
        await message.reply_text("Фото слишком большое. Максимальный размер — 12 МБ.")
        return

    await context.bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
    try:
        telegram_file = await context.bot.get_file(photo.file_id)
        raw = bytes(await telegram_file.download_as_bytearray())
        if len(raw) > MAX_DOWNLOAD_BYTES:
            raise ValueError("Фото слишком большое. Максимальный размер — 12 МБ.")

        if mode == "battle":
            image = await asyncio.to_thread(decode_image, raw)
            metrics = await asyncio.to_thread(measure_photo_quality, image)
            if "battle_first_metrics" not in context.user_data:
                # Store only numeric quality data, never the photo itself.
                context.user_data["battle_first_metrics"] = metrics
                await message.reply_text("Фото A принято. Теперь отправь второе фото — B.")
                return

            first_metrics = context.user_data.pop("battle_first_metrics")
            comparison = compare_quality(first_metrics, metrics)
            context.user_data["credits"] = context.user_data.get("credits", INITIAL_DEMO_CREDITS) - 1
            context.user_data["analyses"] = context.user_data.get("analyses", 0) + 1
            context.user_data.pop("mode", None)
            await message.reply_text(
                comparison + f"\n\nОсталось демо-кредитов: {context.user_data['credits']}",
                reply_markup=home_keyboard(0),
            )
            return

        annotated_bytes, point_count, metrics = await asyncio.to_thread(
            detect_and_draw_face, decode_image(raw)
        )
        if point_count == 0:
            await message.reply_text(
                "Не удалось обнаружить лицо. Демо-кредит не списан.\n"
                "Попробуй чёткое фото, где лицо полностью видно.",
                reply_markup=back_keyboard(),
            )
            context.user_data.pop("mode", None)
            return

        context.user_data["credits"] = context.user_data.get("credits", INITIAL_DEMO_CREDITS) - 1
        context.user_data["analyses"] = context.user_data.get("analyses", 0) + 1
        context.user_data.pop("mode", None)

        output = io.BytesIO(annotated_bytes)
        output.name = "apex_face_map.jpg"
        caption = format_photo_report(mode, point_count, metrics)
        caption += f"\n\nОсталось демо-кредитов: {context.user_data['credits']}"
        await message.reply_photo(
            photo=output,
            caption=caption,
            reply_markup=home_keyboard(0),
        )

    except ValueError as exc:
        await message.reply_text(str(exc))
    except Exception:
        logger.exception("Photo processing failed")
        await message.reply_text(
            "Не получилось обработать снимок. Попробуй другое фото или повтори позже.\n"
            "Исходное фото бот не сохраняет.",
            reply_markup=back_keyboard(),
        )
    finally:
        # Drop local references to uploaded bytes as soon as the handler finishes.
        raw = b""


async def handle_non_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if context.user_data.get("mode"):
        await update.effective_message.reply_text(
            "Пожалуйста, отправь фото как обычное изображение, не как файл-документ."
        )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled bot error", exc_info=context.error)


# ---------------------------------- Main -------------------------------------


def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit(
            "Не найден BOT_TOKEN. Добавь токен как секретную переменную окружения; "
            "не вставляй его в main.py и не публикуй в GitHub."
        )

    try:
        ensure_model()
    except Exception as exc:
        raise SystemExit(
            "Не удалось загрузить модель MediaPipe. Проверь подключение сервера к интернету."
        ) from exc

    application = Application.builder().token(BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("privacy", privacy_command))
    application.add_handler(CommandHandler("delete_data", delete_data_command))
    application.add_handler(CallbackQueryHandler(buttons))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.ALL & ~filters.COMMAND, handle_non_photo))
    application.add_error_handler(error_handler)

    logger.info("APEX PSL demo bot is starting")
    application.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
