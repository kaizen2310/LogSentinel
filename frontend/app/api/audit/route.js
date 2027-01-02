import { NextResponse } from "next/server";

const ML_SERVICE_URL = (
  process.env.ML_SERVICE_URL ||
  process.env.NEXT_PUBLIC_ML_API_URL ||
  "http://localhost:8000"
).replace(/\/$/, "");

export async function POST(request) {
  const apiKey = process.env.API_KEY;
  if (!apiKey) {
    return NextResponse.json(
      { error: "Server API_KEY is not configured in frontend environment." },
      { status: 500 }
    );
  }

  let formData;
  try {
    formData = await request.formData();
  } catch {
    return NextResponse.json({ error: "Invalid multipart form data." }, { status: 400 });
  }

  const file = formData.get("file");
  if (!file) {
    return NextResponse.json({ error: "Missing log file." }, { status: 400 });
  }

  const upstreamForm = new FormData();
  upstreamForm.append("file", file, file.name || "audit.log");

  const upstream = await fetch(`${ML_SERVICE_URL}/api/audit`, {
    method: "POST",
    headers: {
      "X-API-Key": apiKey,
    },
    body: upstreamForm,
    cache: "no-store",
  });

  const text = await upstream.text();
  return new NextResponse(text, {
    status: upstream.status,
    headers: {
      "Content-Type": upstream.headers.get("content-type") || "application/json",
    },
  });
}
