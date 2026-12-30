// Use localgate with the official OpenAI SDK for Node.js.
//
//   npm install openai
//   node examples/openai_sdk_example.mjs
//
// The gateway URL, key and model come from LOCALGATE_URL, LOCALGATE_API_KEY and
// LOCALGATE_MODEL, with the same defaults as examples/openai_sdk_example.py.

import OpenAI from "openai";

const apiKey = process.env.LOCALGATE_API_KEY ?? "lg_your_key_here";
const baseURL = process.env.LOCALGATE_URL ?? "http://localhost:8000/v1";
const model = process.env.LOCALGATE_MODEL ?? "llama3";

const client = new OpenAI({apiKey, baseURL});

async function basicChat() {
  const response = await client.chat.completions.create({
    model,
    messages: [{role: "user", content: "In one sentence: what is an API gateway?"}],
  });
  console.log("Reply:", response.choices[0].message.content);
}

async function streaming() {
  const stream = await client.chat.completions.create({
    model,
    messages: [{role: "user", content: "Count from 1 to 5."}],
    stream: true,
  });
  for await (const chunk of stream) {
    const text = chunk.choices[0]?.delta?.content;
    if (text) process.stdout.write(text);
  }
  console.log();
}

async function memoryAcrossRequests() {
  const memo = new OpenAI({
    apiKey,
    baseURL,
    defaultHeaders: {"X-Session-ID": "example-session"},
  });

  await memo.chat.completions.create({
    model,
    messages: [{role: "user", content: "My name is Ana and I prefer Postgres."}],
  });
  const recalled = await memo.chat.completions.create({
    model,
    messages: [{role: "user", content: "What database do I prefer?"}],
  });
  console.log("Recalled:", recalled.choices[0].message.content);
}

function getWeather(city) {
  return `It is 21 degrees and sunny in ${city}.`;
}

async function toolCalling() {
  // Needs a model that supports tools, for example qwen3:4b on Ollama.
  const tools = [
    {
      type: "function",
      function: {
        name: "get_weather",
        description: "Get the current weather for a city.",
        parameters: {
          type: "object",
          properties: {city: {type: "string"}},
          required: ["city"],
        },
      },
    },
  ];
  const messages = [{role: "user", content: "What is the weather in Lisbon right now?"}];
  const reply = await client.chat.completions.create({model, messages, tools});
  const message = reply.choices[0].message;

  // The model decides whether to use a tool, so a plain answer is a normal outcome.
  if (!message.tool_calls || message.tool_calls.length === 0) {
    console.log("Answered without the tool:", message.content);
    return;
  }

  messages.push(message);
  for (const call of message.tool_calls) {
    const args = JSON.parse(call.function.arguments || "{}");
    console.log(`Tool call: ${call.function.name}(${JSON.stringify(args)})`);
    // The id tells the model which of its calls this result belongs to.
    messages.push({
      role: "tool",
      tool_call_id: call.id,
      content: getWeather(args.city),
    });
  }

  const final = await client.chat.completions.create({model, messages, tools});
  console.log("Answer:", final.choices[0].message.content);
}

console.log("--- basic chat");
await basicChat();
console.log("\n--- streaming");
await streaming();
console.log("\n--- memory across calls");
await memoryAcrossRequests();
console.log("\n--- tool calling");
await toolCalling();
