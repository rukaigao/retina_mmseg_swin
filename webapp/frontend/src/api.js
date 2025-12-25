export async function uploadCases(files, threshold) {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("threshold", String(threshold));

  const res = await fetch(`/api/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

export async function updateThreshold(caseId, threshold) {
  const form = new FormData();
  form.append("case_id", caseId);
  form.append("threshold", String(threshold));

  const res = await fetch(`/api/threshold`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

