import { useEffect, useMemo, useState, type ReactNode } from "react";

type Suite = {
  suite_id: string;
  name: string;
  path: string;
  run_count: number;
};

type Run = {
  run_id: string;
  label: string;
  model_name: string;
  backend: string;
  dataset?: string;
  started_at?: string;
};

type Category = {
  category: string;
  document_count: number;
};

type DocumentRow = {
  sample_id: string;
  pdfClaimId?: string;
  category: string;
  prompt_category: string;
  schema_valid?: boolean;
  json_valid?: boolean;
  key_f1?: number;
  value_similarity_score?: number;
  null_specificity?: number;
  has_pdf: boolean;
};

type DocumentDetail = {
  suite: {
    suite_id: string;
    path: string;
  };
  run: {
    run_id: string;
    label: string;
    config: Record<string, unknown>;
    variant_flags: Record<string, unknown>;
  };
  document: {
    sample_id: string;
    pdfClaimId?: string;
    category: string;
    prompt_category: string;
    dataset_path: string;
    source_pdf_path?: string;
    pdf_available: boolean;
    metadata: Record<string, unknown>;
  };
  prompt: {
    source: string;
    base_prompt: string;
  };
  prediction: {
    json_valid?: boolean;
    schema_valid?: boolean;
    raw_text?: string;
    parsed_json?: unknown;
    validation_errors?: unknown[];
  };
  ground_truth: unknown;
  metrics: Record<string, unknown>;
  latest_review_record?: {
    record_path: string;
    record: {
      prompt?: {
        edited_prompt?: string;
      };
      edited_prediction?: {
        parsed_json?: unknown;
      };
    };
  } | null;
};

type Status = {
  tone: "neutral" | "success" | "error";
  message: string;
};

const api = {
  suites: "/api/suites",
  runs: (suite: string) => `/api/suites/${encode(suite)}/runs`,
  categories: (suite: string, run: string) =>
    `/api/suites/${encode(suite)}/runs/${encode(run)}/categories`,
  documents: (suite: string, run: string, category: string) =>
    `/api/suites/${encode(suite)}/runs/${encode(run)}/documents?category=${encode(category)}`,
  document: (suite: string, run: string, sample: string) =>
    `/api/suites/${encode(suite)}/runs/${encode(run)}/documents/${encode(sample)}`,
  pdf: (suite: string, run: string, sample: string) =>
    `/api/suites/${encode(suite)}/runs/${encode(run)}/documents/${encode(sample)}/pdf`,
  review: (suite: string, run: string, sample: string) =>
    `/api/suites/${encode(suite)}/runs/${encode(run)}/documents/${encode(sample)}/review-record`
};

function App() {
  const [suites, setSuites] = useState<Suite[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [categories, setCategories] = useState<Category[]>([]);
  const [documents, setDocuments] = useState<DocumentRow[]>([]);
  const [selectedSuite, setSelectedSuite] = useState("");
  const [selectedRun, setSelectedRun] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("");
  const [selectedSample, setSelectedSample] = useState("");
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [predictionText, setPredictionText] = useState("");
  const [promptText, setPromptText] = useState("");
  const [status, setStatus] = useState<Status>({
    tone: "neutral",
    message: "Select a suite, model variant, and document."
  });

  useEffect(() => {
    load<Suite[]>(api.suites)
      .then((rows) => {
        setSuites(rows);
        if (rows.length > 0) {
          setSelectedSuite(rows[0].suite_id);
        }
      })
      .catch((error: Error) => setStatus({ tone: "error", message: error.message }));
  }, []);

  useEffect(() => {
    if (!selectedSuite) {
      return;
    }
    setSelectedRun("");
    setRuns([]);
    load<Run[]>(api.runs(selectedSuite))
      .then((rows) => {
        setRuns(rows);
        if (rows.length > 0) {
          setSelectedRun(rows[0].run_id);
        }
      })
      .catch((error: Error) => setStatus({ tone: "error", message: error.message }));
  }, [selectedSuite]);

  useEffect(() => {
    if (!selectedSuite || !selectedRun) {
      return;
    }
    setSelectedCategory("");
    setCategories([]);
    load<Category[]>(api.categories(selectedSuite, selectedRun))
      .then((rows) => {
        setCategories(rows);
        if (rows.length > 0) {
          setSelectedCategory(rows[0].category);
        }
      })
      .catch((error: Error) => setStatus({ tone: "error", message: error.message }));
  }, [selectedSuite, selectedRun]);

  useEffect(() => {
    if (!selectedSuite || !selectedRun || !selectedCategory) {
      return;
    }
    setSelectedSample("");
    setDocuments([]);
    load<DocumentRow[]>(api.documents(selectedSuite, selectedRun, selectedCategory))
      .then((rows) => {
        setDocuments(rows);
        if (rows.length > 0) {
          setSelectedSample(rows[0].sample_id);
        }
      })
      .catch((error: Error) => setStatus({ tone: "error", message: error.message }));
  }, [selectedSuite, selectedRun, selectedCategory]);

  useEffect(() => {
    if (!selectedSuite || !selectedRun || !selectedSample) {
      setDetail(null);
      return;
    }
    load<DocumentDetail>(api.document(selectedSuite, selectedRun, selectedSample))
      .then((value) => {
        setDetail(value);
        setPredictionText(
          pretty(
            value.latest_review_record?.record.edited_prediction?.parsed_json ??
              value.prediction.parsed_json ??
              {}
          )
        );
        setPromptText(
          value.latest_review_record?.record.prompt?.edited_prompt ?? value.prompt.base_prompt
        );
        setStatus({ tone: "neutral", message: "Document loaded." });
      })
      .catch((error: Error) => setStatus({ tone: "error", message: error.message }));
  }, [selectedSuite, selectedRun, selectedSample]);

  const selectedDocumentIndex = useMemo(
    () => documents.findIndex((document) => document.sample_id === selectedSample),
    [documents, selectedSample]
  );
  const selectedDocument = selectedDocumentIndex >= 0 ? documents[selectedDocumentIndex] : null;

  const pdfUrl =
    selectedSuite && selectedRun && selectedSample && detail
      ? `${api.pdf(selectedSuite, selectedRun, selectedSample)}?inline=1`
      : "";

  function moveDocument(offset: number) {
    const next = selectedDocumentIndex + offset;
    if (next >= 0 && next < documents.length) {
      setSelectedSample(documents[next].sample_id);
    }
  }

  function resetEditors() {
    if (!detail) {
      return;
    }
    setPredictionText(pretty(detail.prediction.parsed_json ?? {}));
    setPromptText(detail.prompt.base_prompt);
    setStatus({ tone: "neutral", message: "Editors reset to benchmark values." });
  }

  async function saveReviewRecord() {
    if (!selectedSuite || !selectedRun || !selectedSample) {
      return;
    }
    let parsedPrediction: unknown;
    try {
      parsedPrediction = JSON.parse(predictionText);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Invalid JSON.";
      setStatus({ tone: "error", message });
      return;
    }
    try {
      const response = await fetch(api.review(selectedSuite, selectedRun, selectedSample), {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          edited_prompt: promptText,
          edited_prediction: parsedPrediction
        })
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? `Save failed with ${response.status}`);
      }
      const payload = (await response.json()) as { record_path: string };
      setStatus({
        tone: "success",
        message: `Saved review record: ${payload.record_path}`
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Save failed.";
      setStatus({ tone: "error", message });
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">ClaimBench</p>
          <h1>Prediction Review</h1>
        </div>
        <SelectField
          label="Run suite"
          value={selectedSuite}
          onChange={setSelectedSuite}
          options={suites.map((suite) => ({
            value: suite.suite_id,
            label: `${suite.name} (${suite.run_count})`
          }))}
        />
        <SelectField
          label="Model variant"
          value={selectedRun}
          onChange={setSelectedRun}
          options={runs.map((run) => ({
            value: run.run_id,
            label: run.label
          }))}
        />
        <SelectField
          label="Document class"
          value={selectedCategory}
          onChange={setSelectedCategory}
          options={categories.map((category) => ({
            value: category.category,
            label: `${category.category} (${category.document_count})`
          }))}
        />
        <SelectField
          label="Document"
          value={selectedSample}
          onChange={setSelectedSample}
          options={documents.map((document) => ({
            value: document.sample_id,
            label: document.pdfClaimId ?? document.sample_id
          }))}
        />
        <div className="nav-actions">
          <button onClick={() => moveDocument(-1)} disabled={selectedDocumentIndex <= 0}>
            Previous
          </button>
          <button
            onClick={() => moveDocument(1)}
            disabled={selectedDocumentIndex < 0 || selectedDocumentIndex >= documents.length - 1}
          >
            Next
          </button>
        </div>
      </header>

      <section className="workspace">
        <section className="document-pane">
          <div className="pane-header">
            <div>
              <h2>Original PDF</h2>
              <p>{detail?.document.source_pdf_path ?? "No document selected."}</p>
            </div>
          </div>
          {detail?.document.pdf_available ? (
            <iframe key={pdfUrl} className="pdf-frame" title="Original claim PDF" src={pdfUrl} />
          ) : (
            <div className="empty-state">PDF unavailable for this document.</div>
          )}
        </section>

        <section className="review-pane">
          <div className="metadata-card">
            <div>
              <span>Model</span>
              <strong>{detail?.run.label ?? "—"}</strong>
            </div>
            <div>
              <span>Document</span>
              <strong>{selectedDocument?.pdfClaimId ?? "—"}</strong>
            </div>
            <div>
              <span>Schema</span>
              <strong>{String(detail?.prediction.schema_valid ?? "—")}</strong>
            </div>
            <div>
              <span>Key F1</span>
              <strong>{formatMetric(selectedDocument?.key_f1)}</strong>
            </div>
            <div>
              <span>Value Similarity</span>
              <strong>{formatMetric(selectedDocument?.value_similarity_score)}</strong>
            </div>
            <div>
              <span>Null Specificity</span>
              <strong>{formatMetric(selectedDocument?.null_specificity)}</strong>
            </div>
          </div>

          <div className={`status ${status.tone}`}>{status.message}</div>

          <div className="editor-actions">
            <button onClick={resetEditors} disabled={!detail}>
              Reset
            </button>
            <button className="primary" onClick={saveReviewRecord} disabled={!detail}>
              Save Review Record
            </button>
          </div>

          <section className="editor-grid">
            <Panel title="Editable Prediction JSON">
              <textarea
                value={predictionText}
                onChange={(event) => setPredictionText(event.target.value)}
                spellCheck={false}
              />
            </Panel>
            <Panel title="Ground Truth JSON">
              <textarea value={pretty(detail?.ground_truth ?? {})} readOnly spellCheck={false} />
            </Panel>
            <Panel title="Editable Prompt" className="prompt-panel">
              <textarea
                value={promptText}
                onChange={(event) => setPromptText(event.target.value)}
                spellCheck={false}
              />
            </Panel>
          </section>
        </section>
      </section>
    </main>
  );
}

type SelectOption = {
  value: string;
  label: string;
};

function SelectField({
  label,
  value,
  options,
  onChange
}: {
  label: string;
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
}) {
  return (
    <label className="select-field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {options.length === 0 ? <option value="">No options</option> : null}
        {options.map((option) => (
          <option value={option.value} key={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function Panel({
  title,
  className = "",
  children
}: {
  title: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={`panel ${className}`.trim()}>
      <h3>{title}</h3>
      {children}
    </section>
  );
}

async function load<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail ?? `Request failed with ${response.status}`);
  }
  return (await response.json()) as T;
}

function encode(value: string): string {
  return encodeURIComponent(value);
}

function pretty(value: unknown): string {
  return JSON.stringify(value, null, 2);
}

function formatMetric(value: number | undefined): string {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(3);
}

export default App;
