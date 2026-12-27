import { api } from "sdk";
import { askDoggy, DOGGY_REFUSAL } from "../lib/groq.js";

const MAX_QUESTION_LENGTH = 3000;

function extractNicknameQuestion(text) {
  const match = text.match(/^\s*(?:догги|doggy)(?:\s*[,!:—-]\s*|\s+)/i);
  return match ? text.slice(match[0].length).trim() : null;
}

function extractMentionQuestion(text, username) {
  if (!username) return null;
  const escaped = username.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`^\\s*@${escaped}(?:\\s*[,!:—-]\\s*|\\s+)`, "i");
  const match = text.match(pattern);
  return match ? text.slice(match[0].length).trim() : null;
}

export default async function (message) {
  if (!message?.chat) return;

  const text = message.text || message.caption || "";
  if (!text) return;

  // /start is handled in private chats and groups.
  if (/^\/start(?:@\w+)?(?:\s|$)/i.test(text)) {
    await api.sendMessage({
      chat_id: message.chat.id,
      text:
        "🐶 Привет! Я Doggy AI — помощник по собакам!\n\n" +
        "Примеры:\n" +
        "🐾 Догги, какие породы подходят для квартиры?\n" +
        "🐾 Doggy, можно ли собаке банан?\n" +
        "🐾 Догги, как научить собаку команде «Сидеть»?\n\n" +
        "В группах обращайся ко мне по имени Doggy или через @username. " +
        "Я отвечаю только на вопросы о собаках.",
    });
    return;
  }

  // Keep the original behaviour: AI answers only in groups/supergroups.
  if (!["group", "supergroup"].includes(message.chat.type)) return;
  if (message.from?.is_bot) return;

  let question = extractNicknameQuestion(text);
  if (!question && /@\w+/.test(text)) {
    const me = await api.getMe();
    question = extractMentionQuestion(text, me.username);
  }
  if (!question) return;

  if (question.length > MAX_QUESTION_LENGTH) {
    await api.sendMessage({
      chat_id: message.chat.id,
      text: "🐶 Вопрос слишком длинный. Сократи его до 3000 символов.",
      reply_to_message_id: message.message_id,
    });
    return;
  }

  const status = await api.sendMessage({
    chat_id: message.chat.id,
    text: "🐶 Думаю...",
    reply_to_message_id: message.message_id,
  });

  try {
    const answer = await askDoggy(question);
    await api.editMessageText({
      chat_id: message.chat.id,
      message_id: status.message_id,
      text: answer || DOGGY_REFUSAL,
      link_preview_options: { is_disabled: true },
    });
  } catch (error) {
    console.error("Doggy message handler failed", error?.message || error);
    await api.editMessageText({
      chat_id: message.chat.id,
      message_id: status.message_id,
      text: "🐶 Сейчас не получается получить ответ. Проверь настройки Groq и попробуй позже.",
    });
  }
}
