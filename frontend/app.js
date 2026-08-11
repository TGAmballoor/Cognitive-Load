// Frontend and API are served by the same FastAPI application.
const API_BASE_URL = '/api';
let questions = [
  {
    id: 'C1',
    topic: 'Positive, Negative, or Zero',
    category: 'Coding & Programming',
    subquestions: [
      { id: 'C1-MAIN', difficulty: 'Easy', expectedTime: '3–5 minutes', title: 'Generate a Java or Python number-checking program', text: 'Write a prompt to generate a Java or Python program that checks whether a number is positive, negative, or zero.' },
      { id: 'C1-SUB1', difficulty: 'Easy', expectedTime: '3–5 minutes', title: 'Explain and test the conditions', text: 'Explain how the generated program handles the positive, negative, and zero conditions. Provide one test input and expected output for each condition.' }
    ]
  },
  {
    id: 'L1',
    topic: 'Four-Friend Seating Arrangement',
    category: 'Logical Reasoning',
    subquestions: [
      { id: 'L1-MAIN', difficulty: 'Easy', expectedTime: '3–5 minutes', title: 'Determine the seating order', text: 'Four friends—A, B, C, and D—sit in a row. A sits at one end, B sits immediately to the right of C, and D is not adjacent to A. Determine the final seating order.' },
      { id: 'L1-SUB1', difficulty: 'Easy', expectedTime: '3–5 minutes', title: 'Explain the elimination process', text: 'Show how each condition eliminates invalid seating arrangements. State whether the information produces one unique order or multiple valid orders.' }
    ]
  },
  {
    id: 'A3',
    topic: 'Train Travel Time and Average Speed',
    category: 'Quantitative Aptitude',
    subquestions: [
      { id: 'A3-MAIN', difficulty: 'Medium', expectedTime: '7–10 minutes', title: 'Calculate total travel time and average speed', text: 'A train travels 240 km. It covers the first half at 60 km/h and the second half at 80 km/h, with a 20-minute stop in between. Determine the total travel time and average speed.' },
      { id: 'A3-SUB1', difficulty: 'Medium', expectedTime: '7–10 minutes', title: 'Separate travel and stoppage time', text: 'Calculate the moving time for each half separately, then explain how including the 20-minute stop changes the overall average speed.' }
    ]
  }
];
// Hardcoded assessment catalog. Each task explicitly declares the response
// mode so the workspace cannot show a compiler for a conceptual task.
questions = [
  {
    id: 'C1', topic: 'Number Validation', category: 'Coding & Programming',
    subquestions: [
      { id: 'C1-MAIN', answerMode: 'code', difficulty: 'Easy', expectedTime: '3-5 minutes', title: 'Build a number classifier', text: 'Write a Java or Python program that reads a number and reports whether it is positive, negative, or zero.' },
      { id: 'C1-SUB1', answerMode: 'code', difficulty: 'Easy', expectedTime: '3-5 minutes', title: 'Test and explain the classifier', text: 'Explain the condition order and provide one test input and expected output for positive, negative, and zero values.' }
    ]
  },
  {
    id: 'L1', topic: 'HTTP API Reliability', category: 'Technical Systems',
    subquestions: [
      { id: 'L1-MAIN', answerMode: 'technical', difficulty: 'Easy', expectedTime: '3-5 minutes', title: 'Design an idempotent REST endpoint', text: 'Explain how you would design a payment or order endpoint so a client retry does not create a duplicate operation.' },
      { id: 'L1-SUB1', answerMode: 'technical', difficulty: 'Easy', expectedTime: '3-5 minutes', title: 'Diagnose a duplicate-request incident', text: 'A client timed out and retried a request, producing two records. Identify the likely failure points and propose a safe fix.' }
    ]
  },
  {
    id: 'A3', topic: 'Database Query Performance', category: 'Technical Systems',
    subquestions: [
      { id: 'A3-MAIN', answerMode: 'technical', difficulty: 'Medium', expectedTime: '7-10 minutes', title: 'Investigate a slow database query', text: 'A query scans millions of rows and times out. Describe how you would use indexes and an execution plan to find and fix the bottleneck.' },
      { id: 'A3-SUB1', answerMode: 'technical', difficulty: 'Medium', expectedTime: '7-10 minutes', title: 'Compare pagination strategies', text: 'Explain the trade-offs between offset pagination and cursor pagination for a large table, including consistency and performance.' }
    ]
  }
];
const DEFAULT_QUESTIONS = questions;
const QUESTION_CATALOG_VERSION = 'technical-v2';

const NASA_TLX_DIMENSIONS = [
  { key: 'mental_demand', label: 'Mental demand', help: 'How much thinking, deciding, or calculating was required?' },
  { key: 'physical_demand', label: 'Physical demand', help: 'How much physical activity was required?' },
  { key: 'temporal_demand', label: 'Temporal demand', help: 'How much time pressure did you feel?' },
  { key: 'performance', label: 'Performance', help: 'How successful were you in accomplishing the tasks? 1 = excellent, 10 = poor.' },
  { key: 'effort', label: 'Effort', help: 'How hard did you have to work to achieve your level of performance?' },
  { key: 'frustration', label: 'Frustration', help: 'How insecure, discouraged, irritated, stressed, or annoyed did you feel?' }
];

const state = {
  participant: null,
  participantSessionToken: '',
  current: 0,
  subquestion: 0,
  selectedLLM: '',
  started: false,
  trackingActive: false,
  trackingStartedAt: null,
  startTime: null,
  paas: null,
  nasaTlx: {},
  questionRatings: [],
  answerDraft: '',
  codeDraft: '',
  compilerInput: '',
  compilerLanguage: 'java',
  compilerResult: null,
  codeRunning: false,
  finishing: false,
  chatStreaming: false,
  chatAbortController: null,
  chatStopRequested: false,
  submitting: false,
  answers: [],
  messages: [],
  sessionStart: null,
  assessmentDeadline: null,
  assessmentStage: 'login',
  timeLimitReached: false,
  timerHandle: null,
  tracking: { clicks: 0, tabSwitches: 0 },
  vision: { status: 'Camera not started', latest: null, samples: 0, calibrated: false, lastUpdatedAt: null },
  facial: { status: 'Facial expression not started', latest: null, samples: 0, lastUpdatedAt: null },
  lastInteractionAt: Date.now(),
  authToken: '',
  authRole: '',
  llmProviders: null
};

let cameraStream = null;
let cameraCaptureVideo = null;

// One common timer for BOTH eye tracking and facial-expression analysis.
const SHARED_CAPTURE_FPS = 5;
const SHARED_CAPTURE_INTERVAL_MS = Math.round(1000 / SHARED_CAPTURE_FPS);

let sharedCaptureTimer = null;
let sharedCaptureInFlight = false;

// frame_id starts again from 1 for every question.
let sharedFrameId = 0;


let cameraSecondBuffer = null;

// Completed second summaries wait here until Camera + Behavior for the same
// participant/question/second can be merged into one database row.
const completedCameraSeconds = new Map();
const completedBehaviorSeconds = new Map();
const multimodalSavePromises = new Set();

// Second-level behavioral telemetry buffer (keyboard + mouse + prompt).
let behaviorSecondBuffer = null;
let behaviorSecondTimer = null;
let behaviorPromptCount = 0;
let lastBehaviorPromptAt = null;
let lastBehaviorKeyAt = null;
let lastBehaviorMousePoint = null;

const CAMERA_EMOTIONS = [
  'angry',
  'disgust',
  'fearful',
  'happy',
  'neutral',
  'sad',
  'surprised'
];


let dashboardTimer = null;
const keyboardTracker = new KeyboardTracker({
  pauseThresholdMs: 3000,
  // Keyboard telemetry must remain usable when the optional camera signal is
  // unavailable. Do not make one laptop input device gate another.
  isUserPresent: () => true,
  onIdle: measurements => {
    if (state.started && state.participant) {
      saveKeyboardWithRetry(measurements, 'idle_autosave', false).catch(error => {
        showExamError(`Keyboard tracking autosave failed: ${error.message}`);
      });
    }
  }
});
const mouseTracker = new MouseTracker({
  onSave: measurements => saveMouseMeasurements(measurements)
});

const app = document.getElementById('app');
const PARTICIPANT_STATE_KEY = 'cognitrack_participant_state';
// Versioned so an older saved dark preference cannot override the new
// light-first default for existing browser sessions.
const THEME_STORAGE_KEY = 'cognitrack_theme_v3';
const DASHBOARD_MODE_STORAGE_KEY = 'cognitrack_dashboard_mode';
const DASHBOARD_PARTICIPANT_STORAGE_KEY = 'cognitrack_dashboard_participant';

function currentTheme() {
  return localStorage.getItem(THEME_STORAGE_KEY) === 'dark' ? 'dark' : 'light';
}

function applyTheme(theme = currentTheme()) {
  const selectedTheme = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = selectedTheme;
  localStorage.setItem(THEME_STORAGE_KEY, selectedTheme);
  document.querySelectorAll('[data-theme-toggle]').forEach(button => {
    const lightMode = selectedTheme === 'light';
    button.textContent = lightMode ? '☾ Dark Mode' : '☀ Light Mode';
    button.setAttribute('aria-label', lightMode ? 'Switch to dark mode' : 'Switch to light mode');
  });
}

function themeToggleMarkup() {
  const lightMode = currentTheme() === 'light';
  return `<button class="theme-toggle" data-theme-toggle type="button" aria-label="${lightMode ? 'Switch to dark mode' : 'Switch to light mode'}">${lightMode ? '☾ Dark Mode' : '☀ Light Mode'}</button>`;
}

applyTheme();
document.addEventListener('click', event => {
  if (event.target.closest('[data-theme-toggle]')) {
    applyTheme(currentTheme() === 'light' ? 'dark' : 'light');
  }
});

function saveParticipantState() {
  if (!state.participant || !state.participantSessionToken) return;
  const saved = {
    participant: state.participant,
    participantSessionToken: state.participantSessionToken,
    current: state.current,
    subquestion: state.subquestion,
    questions,
    questionCatalogVersion: QUESTION_CATALOG_VERSION,
    selectedLLM: state.selectedLLM,
    started: state.started,
    startTime: state.startTime,
    paas: state.paas,
    currentQuestionNasaTlx: state.currentQuestionNasaTlx || {},
    answerDraft: state.answerDraft,
    codeDraft: state.codeDraft,
    compilerInput: state.compilerInput,
    compilerLanguage: state.compilerLanguage,
    answers: state.answers,
    messages: state.messages,
    sessionStart: state.sessionStart,
    assessmentDeadline: state.assessmentDeadline,
    assessmentStage: state.assessmentStage,
    timeLimitReached: state.timeLimitReached,
    tracking: state.tracking,
    lastInteractionAt: state.lastInteractionAt
  };
  sessionStorage.setItem(PARTICIPANT_STATE_KEY, JSON.stringify(saved));
}

function clearParticipantState() {
  sessionStorage.removeItem(PARTICIPANT_STATE_KEY);
}

function resetParticipantSession() {
  clearParticipantState();
  state.participant = null;
  state.participantSessionToken = '';
  state.current = 0;
  state.subquestion = 0;
  questions = DEFAULT_QUESTIONS;
  state.selectedLLM = '';
  state.started = false;
  state.startTime = null;
  state.paas = null;
  state.currentQuestionNasaTlx = {};
  state.answerDraft = '';
  state.codeDraft = '';
  state.compilerInput = '';
  state.compilerResult = null;
  state.codeRunning = false;
  state.finishing = false;
  state.chatStreaming = false;
  state.chatAbortController = null;
  state.chatStopRequested = false;
  state.submitting = false;
  state.answers = [];
  state.messages = [];
  state.sessionStart = null;
  state.assessmentDeadline = null;
  state.assessmentStage = 'login';
  state.timeLimitReached = false;
  state.tracking = { clicks: 0, tabSwitches: 0 };
  state.vision = { status: 'Camera not started', latest: null, samples: 0, calibrated: false, lastUpdatedAt: null };
  state.facial = { status: 'Facial expression not started', latest: null, samples: 0, lastUpdatedAt: null };

  stopBehaviorSecondTracking();
  behaviorSecondBuffer = null;
  behaviorPromptCount = 0;
  lastBehaviorPromptAt = null;
  lastBehaviorKeyAt = null;
  lastBehaviorMousePoint = null;
}

function restoreParticipantState() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(PARTICIPANT_STATE_KEY) || 'null');
    if (!saved?.participant || !saved.participantSessionToken) return false;
    Object.assign(state, saved);
    if (saved.questionCatalogVersion === QUESTION_CATALOG_VERSION && Array.isArray(saved.questions) && saved.questions.length === 3) {
      questions = saved.questions;
    } else {
      questions = DEFAULT_QUESTIONS;
    }
    state.currentQuestionNasaTlx = saved.currentQuestionNasaTlx || {};
    state.assessmentStage = saved.assessmentStage || (saved.started ? 'exam' : 'instructions');
    state.finishing = false;
    state.chatStreaming = false;
    state.submitting = false;
    state.codeRunning = false;
    state.vision = { status: 'Camera will reconnect after refresh', latest: null, samples: 0, calibrated: false, lastUpdatedAt: null };
    state.facial = { status: 'Facial expression will reconnect after refresh', latest: null, samples: 0, lastUpdatedAt: null };
    return true;
  } catch (_error) {
    clearParticipantState();
    return false;
  }
}

async function resumeParticipantState() {
  if (!state.assessmentDeadline) {
    renderInstructions();
    return;
  }
  if (Date.now() >= state.assessmentDeadline) {
    clearParticipantState();
    renderLogin();
    return;
  }
  if (state.assessmentStage === 'per-question-rating') {
    const q = currentQuestion();
    renderPerQuestionWorkloadRating(q.id, state.current + 1);
    return;
  }
  const questionWasStarted = state.started;
  // Keep the draft controls active after refresh. The active question was
  // already started before the reload, so starting it again would duplicate
  // its server-side start event.
  state.started = questionWasStarted;
  state.trackingActive = true;
  state.trackingStartedAt = state.started && state.startTime
    ? state.startTime
    : null;
  try {
    await startVisionCamera();
    startSharedTrackingCapture();
  } catch (error) {
    state.vision.status = `Camera unavailable after refresh: ${error.message}`;
  }
  renderExam();
  saveParticipantState();
}

document.addEventListener('keydown', e => {
  if (state.participant) {
    state.lastInteractionAt = Date.now();
    saveParticipantState();
  }
});
document.addEventListener('click', () => { if (state.participant) { state.tracking.clicks++; state.lastInteractionAt = Date.now(); saveParticipantState(); } });
document.addEventListener('scroll', () => { if (state.participant) { state.lastInteractionAt = Date.now(); saveParticipantState(); } }, { passive: true });
document.addEventListener('visibilitychange', () => { if (document.hidden && state.participant) { state.tracking.tabSwitches++; saveParticipantState(); } });


// Second-level keyboard activity. This runs alongside the existing
// KeyboardTracker, which still keeps the question-level summary.
document.addEventListener('keydown', event => {
  if (!state.started || !state.startTime || !state.participant) return;

  // Ignore browser auto-repeat keydown events
  if (event.repeat) return;

  const ignoredKeys = new Set([
    'Shift',
    'Control',
    'Alt',
    'Meta',
    'CapsLock',
    'Tab',
    'Escape'
  ]);

  if (ignoredKeys.has(event.key)) return;

  const now = Date.now();
  rolloverBehaviorSecond(now);
  if (!behaviorSecondBuffer) return;

  behaviorSecondBuffer.keypress_count++;
  behaviorSecondBuffer.typing_active = true;

  if (event.key === 'Backspace') {
    behaviorSecondBuffer.backspace_count++;
  }

  if (lastBehaviorKeyAt !== null) {
    const pauseSeconds = (now - lastBehaviorKeyAt) / 1000;
    if (pauseSeconds >= 3) {
      behaviorSecondBuffer.thinking_pause_seconds = Math.max(
        behaviorSecondBuffer.thinking_pause_seconds,
        roundMetric(pauseSeconds)
      );
    }
  }

  lastBehaviorKeyAt = now;
});


// Second-level mouse activity. The existing MouseTracker remains unchanged
// and continues to provide its question-level summary.
document.addEventListener('mousemove', event => {
  if (!state.started || !state.startTime || !state.participant) return;

  rolloverBehaviorSecond(Date.now());
  if (!behaviorSecondBuffer) return;

  behaviorSecondBuffer.mouse_move_count++;
  behaviorSecondBuffer.mouse_active = true;

  if (lastBehaviorMousePoint) {
    const dx = event.clientX - lastBehaviorMousePoint.x;
    const dy = event.clientY - lastBehaviorMousePoint.y;
    behaviorSecondBuffer.cursor_distance_px += Math.sqrt(dx * dx + dy * dy);
  }

  lastBehaviorMousePoint = {
    x: event.clientX,
    y: event.clientY
  };
}, { passive: true });


document.addEventListener('wheel', event => {
  if (!state.started || !state.startTime || !state.participant || event.deltaY === 0) return;

  const now = Date.now();
  rolloverBehaviorSecond(now);
  if (!behaviorSecondBuffer) return;

  behaviorSecondBuffer.mouse_active = true;
  if (event.deltaY > 0) behaviorSecondBuffer.scroll_down_count++;
  else behaviorSecondBuffer.scroll_up_count++;
  behaviorSecondBuffer.scroll_count++;
}, { passive: true });

function renderLogin() {
  clearInterval(dashboardTimer);
  app.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>Enterprise Cognitive Assessment Platform</small></div></div>
        ${themeToggleMarkup()}
        <div class="role-actions">
          <button class="role-login-btn" id="hostLoginBtn" type="button">Host Login</button>
          <button class="role-login-btn admin" id="adminLoginBtn" type="button">Admin Login</button>
          <button class="role-login-btn dashboard" id="dashboardLoginBtn" type="button">Dashboard Login</button>
          <div class="badge">● Secure Session</div>
        </div>
      </header>
      <section class="login-layout">
        <div class="hero">
          <div class="eyebrow">AI-POWERED TALENT INTELLIGENCE</div>
          <h2>Measure reasoning, coding and AI <span>decision-making.</span></h2>
          <p>Questions adapt to the selected profile while behavioural and interaction analytics run securely in the background.</p>
          <div class="feature-row" role="group" aria-label="Assessment features"><button class="feature-pill" type="button">Encrypted Session</button><button class="feature-pill" type="button">Adaptive Questions</button><button class="feature-pill" type="button">Interaction Analytics</button></div>
          <div class="login-model-wrap" aria-label="Interactive 3D brain model">
            <svg class="neuron-field" viewBox="0 0 760 390" aria-hidden="true" focusable="false">
              <g class="neuron-paths">
                <path d="M32 300 C126 214 115 92 238 108 S364 266 460 176 S634 62 728 116" />
                <path d="M18 136 C142 54 184 198 292 154 S450 54 552 124 S650 308 742 264" />
                <path d="M88 364 C178 298 220 302 292 332 S424 350 488 292 S636 194 708 226" />
              </g>
              <g class="neuron-nodes">
                <circle cx="32" cy="300" r="4"/><circle cx="238" cy="108" r="4"/><circle cx="460" cy="176" r="4"/><circle cx="728" cy="116" r="4"/>
                <circle cx="18" cy="136" r="4"/><circle cx="292" cy="154" r="4"/><circle cx="552" cy="124" r="4"/><circle cx="742" cy="264" r="4"/>
                <circle cx="88" cy="364" r="4"/><circle cx="292" cy="332" r="4"/><circle cx="488" cy="292" r="4"/><circle cx="708" cy="226" r="4"/>
              </g>
              <g class="network-dots">
                <circle cx="76" cy="82" r="2.5"/><circle cx="126" cy="126" r="2"/><circle cx="168" cy="64" r="3"/><circle cx="210" cy="184" r="2.5"/><circle cx="256" cy="76" r="2"/>
                <circle cx="310" cy="48" r="2.5"/><circle cx="346" cy="116" r="2"/><circle cx="390" cy="72" r="3"/><circle cx="430" cy="132" r="2"/><circle cx="492" cy="54" r="2.5"/>
                <circle cx="548" cy="86" r="2"/><circle cx="602" cy="42" r="3"/><circle cx="650" cy="104" r="2.5"/><circle cx="696" cy="72" r="2"/>
                <circle cx="120" cy="238" r="2.5"/><circle cx="178" cy="276" r="2"/><circle cx="226" cy="240" r="3"/><circle cx="278" cy="292" r="2"/><circle cx="338" cy="252" r="2.5"/>
                <circle cx="406" cy="284" r="2"/><circle cx="454" cy="232" r="3"/><circle cx="520" cy="306" r="2.5"/><circle cx="576" cy="246" r="2"/><circle cx="636" cy="292" r="3"/><circle cx="688" cy="334" r="2"/>
                <circle cx="148" cy="346" r="2"/><circle cx="244" cy="356" r="2.5"/><circle cx="364" cy="344" r="2"/><circle cx="428" cy="366" r="2.5"/><circle cx="558" cy="354" r="2"/><circle cx="644" cy="370" r="2.5"/>
              </g>
            </svg>
            <model-viewer
              class="login-model"
              src="assets/brain.glb"
              alt="Interactive 3D brain model"
              camera-controls
              auto-rotate
              auto-rotate-delay="0"
              rotation-per-second="18deg"
              interaction-prompt="none"
              loading="lazy"
              shadow-intensity="0.45"
              exposure="1.05">
            </model-viewer>
          </div>
        </div>
        <form id="loginForm" class="card login-card">
          <h3>Candidate Sign In</h3>
          <div class="field"><label>Full Name</label><input id="fullName" placeholder="Enter full name" required /></div>
          <div class="grid-2">
            <div class="field"><label>Age Group</label><select id="ageGroup" required><option value="">Select age group</option><option>18–22</option><option>23–28</option><option>29–35</option><option>36–45</option><option>46+</option></select></div>
            <div class="field"><label>Domain</label><select id="domain" required><option value="">Select domain</option><option>Artificial Intelligence</option><option>Computer Science</option><option>Data Science</option><option>Software Development</option><option>Other</option></select></div>
          </div>
          <div class="field"><label>AI Familiarity Level</label><select id="level" required><option value="">Select familiarity level</option><option>Beginner</option><option>Intermediate</option><option>Advanced</option></select></div>
          <label class="consent"><input id="consent" type="checkbox" /> <span>I agree to participate in this assessment and allow interaction data to be collected for the stated research purpose.</span></label>
          <button class="primary" type="submit">Login →</button>
          <div class="error" id="loginError"></div>
        </form>
      </section>
    </div>`;

  const loginModel = document.querySelector('.login-model');
  if (loginModel) {
    const keepModelRotating = () => {
      loginModel.autoRotate = true;
    };
    ['pointerdown', 'pointermove', 'pointerup', 'pointercancel', 'touchstart', 'touchmove', 'touchend'].forEach(eventName => {
      loginModel.addEventListener(eventName, keepModelRotating, { passive: true });
    });
    loginModel.addEventListener('load', keepModelRotating, { once: true });
    keepModelRotating();
  }

  document.getElementById('hostLoginBtn').addEventListener('click', () => renderRoleLogin('host'));
  document.getElementById('adminLoginBtn').addEventListener('click', () => renderRoleLogin('admin'));
  document.getElementById('dashboardLoginBtn').addEventListener('click', renderDashboardCredentialLogin);

  document.getElementById('loginForm').addEventListener('submit', async e => {
    e.preventDefault();
    const consent = document.getElementById('consent').checked;
    if (!consent) return document.getElementById('loginError').textContent = 'Consent is required to continue.';
    state.participant = {
      participant_id: '',
      full_name: document.getElementById('fullName').value.trim(),
      age_group: document.getElementById('ageGroup').value,
      domain: document.getElementById('domain').value,
      ai_familiarity: document.getElementById('level').value
    };
    const loginTime = Date.now();
    state.sessionStart = new Date(loginTime).toISOString();
    state.assessmentDeadline = null;
    state.timeLimitReached = false;
    try {
      const result = await safePost('/sessions/start', state.participant);
      state.participant.participant_id = result.participant_id;
      state.participantSessionToken = result.participant_session_token;
      saveParticipantState();
      state.lastInteractionAt = Date.now();
      renderInstructions();
    } catch (error) {
      document.getElementById('loginError').textContent = `Unable to start: ${error.message}`;
      state.participant = null;
      state.assessmentDeadline = null;
    }
  });
}

function renderInstructions() {
  state.assessmentStage = 'instructions';
  app.innerHTML = `<div class="instructions-overlay"><div class="card instructions-card"><div class="instruction-heading"><h2>Assessment Instructions</h2></div><ol><li>You have one hour after clicking <strong>Start Assessment</strong> to complete the entire assessment.</li><li>The assessment contains three tasks.</li><li>Each task has one main question followed by one related sub-question.</li><li>Complete both questions before the assessment advances to the next task.</li><li>Keep your face visible and remain in a well-lit area while camera tracking runs in the background.</li><li>Select an LLM to begin, and switch between ChatGPT, Ollama, and Groq at any time.</li><li>Submit your final answer for all six questions.</li></ol><button class="primary" id="startAssessment" type="button">Start Assessment</button></div></div>`;
  saveParticipantState();
  document.getElementById('startAssessment').addEventListener('click', async event => {
    const button = event.currentTarget;
    button.disabled = true;
    button.textContent = 'Requesting webcam permission…';
    try {
      await startVisionCamera();
      const assessmentStartedAt = new Date().toISOString();
      const assessment = await safePost('/sessions/assessment-start', {
        participant_id: state.participant.participant_id,
        assessment_started_at: assessmentStartedAt,
        camera_permission: 'granted',
        calibration_status: 'not-required'
      }, state.participantSessionToken);
      button.textContent = 'Starting technical assessment...';
      button.textContent = 'Groq is generating your questionsâ€¦';
      // The assessment catalog is intentionally hardcoded so question
      // identity and answer mode remain deterministic.
      questions = DEFAULT_QUESTIONS;
      state.sessionStart = assessment.assessment_started_at;
      state.assessmentDeadline = new Date(assessment.assessment_started_at).getTime() + 60 * 60 * 1000;
      state.assessmentStage = 'exam';
      state.timeLimitReached = false;
      state.trackingActive = true;
      state.trackingStartedAt = null;
      saveParticipantState();
      renderExam();
      

      startSharedTrackingCapture();
    } catch (error) {
      state.vision.status = `Assessment start failed: ${error.message}`;
      button.disabled = false;
      button.textContent = 'Start Assessment';
      const existing = document.getElementById('cameraStartError');
      if (existing) existing.textContent = error.message;
      else button.insertAdjacentHTML('afterend', `<div class="error" id="cameraStartError">${escapeHtml(error.message)}</div>`);
      stopVisionCamera();
    }
  });
}

function currentQuestion() {
  const group = questions[state.current];
  const questionPart = state.subquestion === 0 ? 'Main Question' : 'Sub-question 1 of 1';
  return { ...group, ...group.subquestions[state.subquestion], topicId: group.id, questionPart };
}

function renderLlmOption(name, configuredKey) {
  const configured = state.llmProviders?.[configuredKey];
  const unavailable = configured === false;
  const selected = state.selectedLLM === name;
  return `<option value="${name}" ${selected ? 'selected' : ''} ${unavailable ? 'disabled' : ''}>${name}${unavailable ? ' (not configured)' : ''}</option>`;
}

function renderExam() {
  state.assessmentStage = 'exam';
  const q = currentQuestion();
  const codingQuestion = q.answerMode === 'code';
  const answerLabel = q.answerMode === 'code' ? 'Your Final Answer' : 'Your Technical Response';
  const answerPlaceholder = q.answerMode === 'code'
    ? 'Paste or write your final answer here...'
    : 'Explain your approach, assumptions, diagnosis, and proposed solution...';
  app.innerHTML = `
    <div class="exam-shell">
      <header class="exam-top">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>${state.participant.participant_id}</small></div></div>
        <div class="center">Task ${state.current + 1} of ${questions.length} · ${q.questionPart}</div>
        <div class="exam-actions"><div class="timer" id="timer">--:--</div><button class="danger-btn" id="endSession" ${state.finishing ? 'disabled' : ''}>${state.finishing ? 'Ending Session…' : 'End Session'}</button></div>
      </header>
      <main class="exam-grid">
        <section class="stack">
          <article class="card panel">
            <div class="section-label">${q.questionPart} · ${q.category} · ${q.difficulty}</div>
            <h2 class="question-title">${q.title}</h2>
            <p class="question-text">${q.text}</p>
          </article>
          ${codingQuestion ? `<article class="card panel">
            <div class="section-label">Online Code Compiler</div>
             <p class="compiler-note">Choose Java or Python, then run your code in an external sandbox before submitting. Java runs use <code>public class Main</code>; a different public class name is normalized automatically.</p>
            <label class="compiler-input-label" for="compilerLanguage">Programming language</label>
            <select id="compilerLanguage" class="compiler-language" ${state.started ? '' : 'disabled'}><option value="java" ${state.compilerLanguage === 'java' ? 'selected' : ''}>Java</option><option value="python" ${state.compilerLanguage === 'python' ? 'selected' : ''}>Python</option></select>
            <textarea id="codeEditor" class="code-editor" spellcheck="false" placeholder="${state.compilerLanguage === 'java' ? 'public class Main {\n  public static void main(String[] args) {\n    // write your code here\n  }\n}' : 'print(\"Hello, world!\")'}" ${state.started ? '' : 'disabled'}>${escapeHtml(state.codeDraft)}</textarea>
            <label class="compiler-input-label" for="compilerInput">Standard input (optional)</label>
            <textarea id="compilerInput" class="compiler-input" spellcheck="false" placeholder="Input passed to your program" ${state.started ? '' : 'disabled'}>${escapeHtml(state.compilerInput)}</textarea>
            <div class="actions"><button class="secondary" id="runCode" ${state.started && !state.codeRunning ? '' : 'disabled'}>${state.codeRunning ? 'Running…' : 'Run Code'}</button></div>
            ${renderCompilerResult()}</article>` : ''}
          <article class="card panel">
            <div class="section-label">${answerLabel}</div>
            <textarea id="answer" class="answer-box" placeholder="${answerPlaceholder}" ${state.started ? '' : 'disabled'}>${escapeHtml(state.answerDraft)}</textarea>
            <div class="actions"><button class="success-btn" id="submitAnswer" ${state.submitting ? 'disabled' : ''}>${state.submitting ? 'Submitting...' : 'Submit Answer'}</button></div>
            <div class="error" id="examError"></div>
          </article>
          <nav class="card panel question-navigation" aria-label="Question navigation">
            <button class="secondary" id="previousQuestion" type="button" ${state.current === 0 && state.subquestion === 0 || state.started || state.submitting ? 'disabled' : ''}>Previous</button>
            <span>Question ${state.current + 1} of ${questions.length}</span>
            <button class="secondary" id="skipQuestion" type="button" ${state.started || state.submitting ? 'disabled' : ''}>Skip question</button>
          </nav>
          <article class="card panel" id="visionMetricsPanel">
            <div class="section-label">Live Behaviour</div>
            <div id="visionMetrics">${renderVisionMetrics()}</div>
          </article>
        </section>
        <aside class="stack">
          <article class="card panel">
            <div class="section-label">Choose AI Model</div>
            <p style="color:var(--muted)">Choose the AI model for this question part.</p>
            <select class="ai-model-select" id="aiModelSelect">
              <option value="">Select an AI model</option>
              ${renderLlmOption('ChatGPT', 'chatgpt_configured')}
              ${renderLlmOption('Ollama', 'ollama_configured')}
              ${renderLlmOption('Groq', 'groq_configured')}
            </select>
          </article>
          ${state.selectedLLM ? `<article class="card panel chat-box">
            <div class="section-label">Ask ${state.selectedLLM}</div>
            <div class="messages" id="messages">${renderMessages()}</div>
            <div class="chat-row"><input id="chatInput" class="chat-input" placeholder="${state.selectedLLM ? `Ask ${state.selectedLLM}...` : 'Choose an AI model first'}" ${state.started && !state.chatStreaming ? '' : 'disabled'} />${state.chatStreaming ? '<button class="primary ask-model-btn stop-model-btn" style="width:auto" id="stopChat" type="button" title="Stop generating" aria-label="Stop generating">■</button>' : `<button class="primary ask-model-btn" style="width:auto" id="sendChat" type="button">${state.selectedLLM ? `Ask ${state.selectedLLM}` : 'Send'}</button>`}</div>
          </article>` : ''}
        </aside>
      </main>
    </div>`;

  bindExamEvents(q);
  startDisplayTimer();
  saveParticipantState();
}

function renderVisionMetrics() {
  const eye = state.vision.latest;
  const facial = state.facial.latest;
  const now = Date.now();
  const eyeAge = state.vision.lastUpdatedAt === null ? null : Math.max(0, now - state.vision.lastUpdatedAt);
  const facialAge = state.facial.lastUpdatedAt === null ? null : Math.max(0, now - state.facial.lastUpdatedAt);
  const freshness = `Eye ${eyeAge !== null && eyeAge <= 3000 ? 'live' : 'stale'}${eyeAge === null ? '' : ` (${Math.round(eyeAge / 1000)}s ago)`} · Facial ${facialAge !== null && facialAge <= 3000 ? 'live' : 'stale'}${facialAge === null ? '' : ` (${Math.round(facialAge / 1000)}s ago)`}`;

  if (!eye && !facial) {
    return `<div class="vision-status"><strong>Tracking:</strong> ${escapeHtml(state.vision.status || 'Starting')} · ${escapeHtml(state.facial.status || 'Starting')}</div><small>Eye and facial metrics will appear shortly after Start Assessment.</small>`;
  }

  const eyeMetrics = eye ? `
    <span>Eye direction <strong>${escapeHtml(eye.direction || '—')}</strong></span>
    <span>Blinks <strong>${Number(eye.blink_count || 0)}</strong></span>
    <span>Fatigue <strong>${escapeHtml(eye.fatigue || '—')}</strong></span>
    <span>Tracking confidence <strong>${Math.round(Number(eye.tracking_confidence || 0) * 100)}%</strong></span>
  ` : '<span>Eye tracking <strong>Waiting</strong></span>';

  const facialMetrics = facial ? `
  <span>
    Facial expression
    <strong>
      ${escapeHtml(
        facial.emotion || 'unknown'
      )}
    </strong>
  </span>

  <span>
    Model confidence
    <strong>
      ${Math.round(
        Number(
          facial.confidence || 0
        ) * 100
      )}%
    </strong>
  </span>

  <span>
    Facial frame
    <strong>
      ${Number(
        facial.frame_id || 0
      )}
    </strong>
  </span>

  <span>
    Second
    <strong>
      ${Number(
        facial.elapsed_second || 0
      )}
    </strong>
  </span>
` : `
  <span>
    Facial expression
    <strong>Waiting</strong>
  </span>
`;

  return `<div class="vision-metrics">${eyeMetrics}${facialMetrics}</div><small class="vision-freshness">${escapeHtml(freshness)}. Values are current only when marked live.</small>`;
}

function refreshVisionMetrics() {
  const container = document.getElementById('visionMetrics');
  if (container) container.innerHTML = renderVisionMetrics();
}

async function startVisionCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Webcam access requires HTTPS or localhost');
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    cameraCaptureVideo = document.createElement('video');
    cameraCaptureVideo.srcObject = cameraStream;
    cameraCaptureVideo.muted = true;
    cameraCaptureVideo.playsInline = true;
    await cameraCaptureVideo.play();
    state.vision.status = 'Camera connected; eye tracking active';
    state.vision.calibrated = true;
  } catch (error) {
  state.vision.status = `Camera unavailable: ${error.message}`;
    throw new Error(`Webcam access is required to start the assessment: ${error.message}`);
  }
}

function stopVisionCamera() {
  stopSharedTrackingCapture();

  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
  }

  cameraStream = null;
  cameraCaptureVideo = null;

  state.vision.calibrated = false;
  state.vision.status = 'Camera stopped';
  state.facial.status = 'Facial expression stopped';
}

function startSharedTrackingCapture() {
  stopSharedTrackingCapture();

  state.vision.status = 'Eye tracking starting';
  state.facial.status = 'Facial tracking starting';

  sharedCaptureTimer = setInterval(() => {
    captureSharedTrackingFrame().catch(error => {
      console.error('Shared tracking frame failed:', error);

      state.vision.status = `Tracking paused: ${error.message}`;
      state.facial.status = `Tracking paused: ${error.message}`;
    });
  }, SHARED_CAPTURE_INTERVAL_MS);

  // Send the first shared frame immediately after Start Assessment instead
  // of waiting for the first interval tick or an AI model selection.
  captureSharedTrackingFrame().catch(error => {
    console.error('Initial shared tracking frame failed:', error);
    state.vision.status = `Tracking paused: ${error.message}`;
    state.facial.status = `Tracking paused: ${error.message}`;
    refreshVisionMetrics();
  });
}


function stopSharedTrackingCapture() {
  if (sharedCaptureTimer !== null) {
    clearInterval(sharedCaptureTimer);
  }

  sharedCaptureTimer = null;
}


function metricNumber(value) {
  const number = Number(value);

  return Number.isFinite(number)
    ? number
    : null;
}


function metricBoolean(value) {
  if (value === true || value === 1) {
    return true;
  }

  const normalized =
    String(value || '')
      .trim()
      .toLowerCase();

  return (
    normalized === 'true' ||
    normalized === '1' ||
    normalized === 'yes'
  );
}


function roundMetric(value) {
  return Math.round(value * 1_000_000) / 1_000_000;
}


function meanMetric(values) {
  const numbers =
    values
      .map(metricNumber)
      .filter(value => value !== null);

  if (!numbers.length) {
    return 0;
  }

  return roundMetric(
    numbers.reduce(
      (total, value) => total + value,
      0
    ) / numbers.length
  );
}


function minMetric(values) {
  const numbers =
    values
      .map(metricNumber)
      .filter(value => value !== null);

  return numbers.length
    ? roundMetric(Math.min(...numbers))
    : 0;
}


function maxMetric(values) {
  const numbers =
    values
      .map(metricNumber)
      .filter(value => value !== null);

  return numbers.length
    ? roundMetric(Math.max(...numbers))
    : 0;
}


function dominantValue(
  values,
  fallback = 'unknown'
) {
  const cleaned =
    values
      .map(value =>
        String(value || '')
          .trim()
          .toLowerCase()
      )
      .filter(value =>
        value &&
        value !== 'unknown' &&
        value !== 'none'
      );

  if (!cleaned.length) {
    return fallback;
  }

  const counts = new Map();

  for (const value of cleaned) {
    counts.set(
      value,
      (counts.get(value) || 0) + 1
    );
  }

  let winner = cleaned[0];
  let winnerCount = 0;

  for (const [value, count] of counts) {
    if (count > winnerCount) {
      winner = value;
      winnerCount = count;
    }
  }

  return winner;
}


function countValueChanges(values) {
  const cleaned =
    values
      .map(value =>
        String(value || '')
          .trim()
          .toLowerCase()
      )
      .filter(value =>
        value &&
        value !== 'unknown' &&
        value !== 'none'
      );

  let changes = 0;

  for (let index = 1;
       index < cleaned.length;
       index++) {

    if (
      cleaned[index] !==
      cleaned[index - 1]
    ) {
      changes++;
    }
  }

  return changes;
}


function analyzePromptSentimentLocal(message) {
  const normalized = String(message || '')
    .toLowerCase()
    .replace(/[^a-z0-9']+/g, ' ')
    .trim();

  const words = normalized ? normalized.split(/\s+/) : [];

  const positive = new Set([
    'good', 'great', 'excellent', 'helpful', 'easy', 'clear', 'thanks',
    'thank', 'love', 'happy', 'correct', 'works', 'working', 'solved',
    'confident', 'appreciate'
  ]);

  const negative = new Set([
    'bad', 'wrong', 'difficult', 'hard', 'confused', 'confusing', 'unclear',
    'stuck', 'hate', 'angry', 'frustrated', 'frustrating', 'fail', 'failing',
    'error', 'problem', 'issue', 'unsure', 'lost', 'cannot', "can't"
  ]);

  const positivePhrases = {
    'thank you': 2,
    'very helpful': 2,
    'makes sense': 2,
    'works well': 2,
    'i understand': 1,
    'i got it': 1
  };

  const negativePhrases = {
    'do not understand': 2,
    "don't understand": 2,
    'not clear': 2,
    'not working': 2,
    "doesn't work": 2,
    'cannot solve': 2,
    "can't solve": 2,
    'i am confused': 2,
    "i'm confused": 2,
    'no idea': 2,
    'need help': 1
  };

  let score = 0;

  for (const word of words) {
    if (positive.has(word)) score++;
    if (negative.has(word)) score--;
  }

  for (const [phrase, weight] of Object.entries(positivePhrases)) {
    if (normalized.includes(phrase)) score += weight;
  }

  for (const [phrase, weight] of Object.entries(negativePhrases)) {
    if (normalized.includes(phrase)) score -= weight;
  }

  return score > 0
    ? 'positive'
    : score < 0
      ? 'negative'
      : 'neutral';
}


function multimodalSecondKey(summary) {
  return [
    summary.participant_id,
    summary.question_id,
    summary.task_number,
    summary.elapsed_second
  ].join('|');
}


function trySaveMultimodalSecond(key, force = false) {
  const camera = completedCameraSeconds.get(key) || null;
  const behavior = completedBehaviorSeconds.get(key) || null;

  // During normal processing, wait for both summaries.
  if (!force && (!camera || !behavior)) {
    return Promise.resolve(null);
  }

  if (!camera && !behavior) {
    return Promise.resolve(null);
  }

  const reference = camera || behavior;

  // Remove before the HTTP request so the same second cannot be scheduled
  // twice. Failed requests restore the summaries for a later retry.
  completedCameraSeconds.delete(key);
  completedBehaviorSeconds.delete(key);

  const payload = {
    participant_id: reference.participant_id,
    question_id: reference.question_id,
    task_number: reference.task_number,
    elapsed_second: reference.elapsed_second,
    camera,
    behavior
  };

  let savePromise;

  savePromise = safePost(
    '/multimodal-tracking/second',
    payload,
    state.participantSessionToken
  )
    .catch(error => {
      console.error('Multimodal second save failed:', error);

      if (camera) {
        completedCameraSeconds.set(key, camera);
      }

      if (behavior) {
        completedBehaviorSeconds.set(key, behavior);
      }

      return null;
    })
    .finally(() => {
      multimodalSavePromises.delete(savePromise);
    });

  multimodalSavePromises.add(savePromise);
  return savePromise;
}


function registerCameraSecondSummary(summary) {
  const key = multimodalSecondKey(summary);
  completedCameraSeconds.set(key, summary);
  void trySaveMultimodalSecond(key);
}


function registerBehaviorSecondSummary(summary) {
  const key = multimodalSecondKey(summary);
  completedBehaviorSeconds.set(key, summary);
  void trySaveMultimodalSecond(key);
}


async function waitForMultimodalSaves() {
  while (multimodalSavePromises.size) {
    const pending = Array.from(multimodalSavePromises);
    await Promise.allSettled(pending);
  }
}


async function flushUnmatchedMultimodalSeconds(questionId) {
  const keys = new Set([
    ...completedCameraSeconds.keys(),
    ...completedBehaviorSeconds.keys()
  ]);

  const matchingKeys = Array.from(keys).filter(key => {
    const summary =
      completedCameraSeconds.get(key) ||
      completedBehaviorSeconds.get(key);

    return summary && summary.question_id === questionId;
  });

  for (const key of matchingKeys) {
    for (let attempt = 0; attempt < 3; attempt++) {
      await trySaveMultimodalSecond(key, true);
      if (!completedCameraSeconds.has(key) && !completedBehaviorSeconds.has(key)) break;
    }
  }

  await waitForMultimodalSaves();
}


function buildCameraSecondSummary(buffer) {
  const frames = buffer.frames;

  // ---------------------------
  // EYE FRAME RESULTS
  // ---------------------------
  const eyeSamples = frames
    .map(frame => frame.eye)
    .filter(Boolean);

  const validEyeSamples = eyeSamples.filter(sample =>
    metricBoolean(sample.face_detected)
  );

  const directions = validEyeSamples.map(sample => sample.direction);
  const fatigueValues = validEyeSamples.map(sample => sample.fatigue);

  const blinkCounts = eyeSamples
    .map(sample => metricNumber(sample.blink_count))
    .filter(value => value !== null);

  const blinkLatencies = validEyeSamples
    .map(sample => metricNumber(sample.blink_latency_ms))
    .filter(value => value !== null && value > 0);

  // ---------------------------
  // FACIAL FRAME RESULTS
  // ---------------------------
  const facialSamples = frames
    .map(frame => frame.facial)
    .filter(Boolean);

  const facialDetectedSamples = facialSamples.filter(sample =>
    metricBoolean(sample.face_detected)
  );

  const validFacialSamples = facialDetectedSamples.filter(sample => {
    const emotion = String(sample.emotion || '')
      .trim()
      .toLowerCase();

    return CAMERA_EMOTIONS.includes(emotion);
  });

  const emotions = validFacialSamples.map(sample =>
    String(sample.emotion).toLowerCase()
  );

  const facialCount = validFacialSamples.length;

  const emotionRatio = emotion => {
    if (!facialCount) {
      return 0;
    }

    const count = emotions.filter(value => value === emotion).length;
    return roundMetric(count / facialCount);
  };

  return {
    participant_id: buffer.participant_id,
    question_id: buffer.question_id,
    task_number: buffer.task_number,
    elapsed_second: buffer.elapsed_second,

    first_frame_id: buffer.first_frame_id,
    last_frame_id: buffer.last_frame_id,
    frame_count: frames.length,
    paired_frame_count: frames.filter(frame => frame.eye && frame.facial).length,

    first_captured_at: buffer.first_captured_at,
    last_captured_at: buffer.last_captured_at,

    // ===========================
    // EYE FEATURES
    // ===========================
    eye_sample_count: eyeSamples.length,

    eye_face_detected_ratio: eyeSamples.length
      ? roundMetric(validEyeSamples.length / eyeSamples.length)
      : 0,

    mean_ear: meanMetric(validEyeSamples.map(sample => sample.ear)),
    min_ear: minMetric(validEyeSamples.map(sample => sample.ear)),
    max_ear: maxMetric(validEyeSamples.map(sample => sample.ear)),

    mean_perclos: meanMetric(validEyeSamples.map(sample => sample.perclos)),
    max_perclos: maxMetric(validEyeSamples.map(sample => sample.perclos)),

    dominant_gaze: dominantValue(directions),
    gaze_change_count: countValueChanges(directions),

    // VisionAnalyzer returns saccade as a categorical string:
    // "fast" = saccade event, "focused" = no saccade event.
    saccade_count: validEyeSamples.filter(sample =>
      String(sample.saccade || '')
        .trim()
        .toLowerCase() === 'fast'
    ).length,

    blink_events: validEyeSamples.filter(sample =>
      metricBoolean(sample.blinked)
    ).length,

    // blink_count is cumulative in the Eye analyzer, so never sum it.
    blink_count_end: blinkCounts.length
      ? Math.max(...blinkCounts)
      : 0,

    mean_blink_latency_ms: meanMetric(blinkLatencies),
    mean_head_pitch: meanMetric(validEyeSamples.map(sample => sample.head_pitch)),
    mean_head_yaw: meanMetric(validEyeSamples.map(sample => sample.head_yaw)),
    dominant_fatigue: dominantValue(fatigueValues),
    mean_tracking_confidence: meanMetric(
      validEyeSamples.map(sample => sample.tracking_confidence)
    ),

    // ===========================
    // FACIAL FEATURES
    // ===========================
    facial_sample_count: facialSamples.length,

    facial_face_detected_ratio: facialSamples.length
      ? roundMetric(facialDetectedSamples.length / facialSamples.length)
      : 0,

    dominant_emotion: dominantValue(emotions),
    mean_emotion_confidence: meanMetric(
      validFacialSamples.map(sample => sample.model_confidence)
    ),
    emotion_change_count: countValueChanges(emotions),

    angry_ratio: emotionRatio('angry'),
    disgust_ratio: emotionRatio('disgust'),
    fearful_ratio: emotionRatio('fearful'),
    happy_ratio: emotionRatio('happy'),
    neutral_ratio: emotionRatio('neutral'),
    sad_ratio: emotionRatio('sad'),
    surprised_ratio: emotionRatio('surprised')
  };
}


async function flushCameraSecondBuffer() {
  if (!cameraSecondBuffer || !cameraSecondBuffer.frames.length) {
    cameraSecondBuffer = null;
    return;
  }

  const completedBuffer = cameraSecondBuffer;
  cameraSecondBuffer = null;

  const summary = buildCameraSecondSummary(completedBuffer);
  registerCameraSecondSummary(summary);
}


async function addFrameToCameraSecondBuffer(
  frameMetadata,
  eyeMetrics,
  facialMetrics
) {
  const newSecondStarted =
    cameraSecondBuffer &&
    (
      cameraSecondBuffer.question_id !== frameMetadata.question_id ||
      cameraSecondBuffer.elapsed_second !== frameMetadata.elapsed_second
    );

  if (newSecondStarted) {
    await flushCameraSecondBuffer();
  }

  if (!cameraSecondBuffer) {
    cameraSecondBuffer = {
      participant_id: frameMetadata.participant_id,
      question_id: frameMetadata.question_id,
      task_number: frameMetadata.task_number,
      elapsed_second: frameMetadata.elapsed_second,
      first_frame_id: frameMetadata.frame_id,
      last_frame_id: frameMetadata.frame_id,
      first_captured_at: frameMetadata.captured_at,
      last_captured_at: frameMetadata.captured_at,
      frames: []
    };
  }

  cameraSecondBuffer.last_frame_id = frameMetadata.frame_id;
  cameraSecondBuffer.last_captured_at = frameMetadata.captured_at;

  cameraSecondBuffer.frames.push({
    frame_id: frameMetadata.frame_id,
    eye: eyeMetrics,
    facial: facialMetrics
  });
}


async function waitForSharedCaptureIdle(timeoutMs = 2000) {
  const startedAt = Date.now();

  while (
    sharedCaptureInFlight &&
    Date.now() - startedAt < timeoutMs
  ) {
    await new Promise(resolve => setTimeout(resolve, 20));
  }
}


function createBehaviorSecondBuffer(elapsedSecond) {
  const q = currentQuestion();

  return {
    participant_id: state.participant.participant_id,
    question_id: q.id,
    task_number: state.current + 1,
    elapsed_second: elapsedSecond,
    captured_at: new Date().toISOString(),

    // Keyboard
    keypress_count: 0,
    backspace_count: 0,
    typing_active: false,
    thinking_pause_seconds: 0,

    // Mouse
    mouse_move_count: 0,
    cursor_distance_px: 0,
    scroll_up_count: 0,
    scroll_down_count: 0,
    scroll_count: 0,
    mouse_active: false,

    // Prompt
    prompt_sent: false,
    prompt_length_words: 0,
    prompt_count_so_far: behaviorPromptCount,
    time_since_last_prompt_seconds: 0,
    prompt_sentiment: 'none'
  };
}


function currentBehaviorSecond(now = Date.now()) {
  if (!state.startTime) return 1;

  return Math.floor(
    Math.max(0, now - state.startTime) / 1000
  ) + 1;
}


async function saveBehaviorSecond(buffer) {
  if (!buffer) return;

  // Avoid long floating-point tails from pointer-distance accumulation.
  buffer.cursor_distance_px = roundMetric(buffer.cursor_distance_px);

  registerBehaviorSecondSummary({
    ...buffer
  });
}


function rolloverBehaviorSecond(now = Date.now()) {
  if (!state.started || !state.startTime || !state.participant) return;

  const elapsedSecond = currentBehaviorSecond(now);

  if (!behaviorSecondBuffer) {
    behaviorSecondBuffer = createBehaviorSecondBuffer(elapsedSecond);
    return;
  }

  if (elapsedSecond <= behaviorSecondBuffer.elapsed_second) return;

  const completedBuffer = behaviorSecondBuffer;
  behaviorSecondBuffer = createBehaviorSecondBuffer(elapsedSecond);

  // Saving happens asynchronously so input capture is not blocked.
  void saveBehaviorSecond(completedBuffer);
}


function startBehaviorSecondTracking() {
  stopBehaviorSecondTracking();

  behaviorSecondBuffer = createBehaviorSecondBuffer(1);
  behaviorSecondTimer = setInterval(() => {
    rolloverBehaviorSecond(Date.now());
  }, 200);
}


function stopBehaviorSecondTracking() {
  if (behaviorSecondTimer !== null) {
    clearInterval(behaviorSecondTimer);
  }

  behaviorSecondTimer = null;
}


async function captureSharedTrackingFrame() {
  // Camera, eye, and facial tracking start with the assessment. Question-level
  // input tracking still starts only after the user selects an AI model.
  if (
    !state.vision.calibrated ||
    !state.trackingActive ||
    !state.started ||
    !(state.trackingStartedAt || state.startTime) ||
    state.submitting ||
    state.finishing ||
    !cameraStream ||
    !state.participant ||
    sharedCaptureInFlight ||
    !cameraCaptureVideo?.videoWidth
  ) {
    return;
  }

  const track = cameraStream.getVideoTracks()[0];

  if (!track || track.readyState !== 'live') {
    state.vision.status = 'Camera stream unavailable';
    state.facial.status = 'Camera stream unavailable';
    return;
  }

  sharedCaptureInFlight = true;

  try {
    // ---------------------------------------------------------
    // 1. CAPTURE THE WEBCAM IMAGE ONLY ONCE
    // ---------------------------------------------------------

    const canvas = document.createElement('canvas');

    canvas.width = 320;

    canvas.height = Math.round(
      320 *
      cameraCaptureVideo.videoHeight /
      cameraCaptureVideo.videoWidth
    );

    const context = canvas.getContext('2d');

    if (!context) {
      throw new Error('Unable to create shared tracking canvas');
    }

    context.drawImage(
      cameraCaptureVideo,
      0,
      0,
      canvas.width,
      canvas.height
    );

    // ONE image used by both components.
    const image = canvas.toDataURL(
      'image/jpeg',
      0.75
    );


    // ---------------------------------------------------------
    // 2. CREATE COMMON FRAME INFORMATION
    // ---------------------------------------------------------

    const now = Date.now();

    const q = currentQuestion();

    const frameId = ++sharedFrameId;

    const elapsedMs = Math.max(0, now - state.startTime);

    const elapsedSecond =
      Math.floor(elapsedMs / 1000) + 1;

    const capturedAt =
      new Date(now).toISOString();


    // ---------------------------------------------------------
    // 3. COMMON METADATA
    // ---------------------------------------------------------

    const commonFrameData = {
      participant_id:
        state.participant.participant_id,

      question_id:
        q.id,

      task_number:
        state.current + 1,

      frame_id:
        frameId,

      elapsed_ms:
        elapsedMs,

      elapsed_second:
        elapsedSecond,

      captured_at:
        capturedAt,

      image:
        image
    };
    // ---------------------------------------------------------
    // 5. SEND THE SAME FRAME TO BOTH COMPONENTS
    // ---------------------------------------------------------

    const [eyeResult, facialResult] =
      await Promise.allSettled([

        safePost(
          '/eye-tracking/frame',
          {
            ...commonFrameData,

            // Persist every analyzed Eye frame for the dedicated Eye Tracking
            // Admin table and CSV export.
            // Raw frames are unnecessary for the synchronized aggregates.
            // Keep the legacy endpoint available, but do not create a 5 FPS
            // database stream during normal assessment capture.
            persist: false
          },
          state.participantSessionToken
        ),

        safePost(
          '/facial-expression/frame',
          commonFrameData,
          state.participantSessionToken
        )

      ]);


    // ---------------------------------------------------------
    // 6. HANDLE EYE RESULT
    // ---------------------------------------------------------

    if (eyeResult.status === 'fulfilled') {

      const result = eyeResult.value;

      if (result) {
        state.vision.latest = {
          ...(state.vision.latest || {}),
          ...result.metrics
        };

        state.vision.samples++;
        state.vision.lastUpdatedAt = Date.now();

        state.vision.status =
          result.metrics?.face_detected
            ? 'Analysis active'
            : 'No face detected';
      }

    } else {

      console.error(
        'Eye tracking failed:',
        eyeResult.reason
      );

      state.vision.status =
        `Eye tracking paused: ${
          eyeResult.reason?.message ||
          'Unknown error'
        }`;
    }


    // ---------------------------------------------------------
    // 7. HANDLE FACIAL RESULT
    // ---------------------------------------------------------

    if (facialResult.status === 'fulfilled') {

      const response =
        facialResult.value || {};

      const frameResult =
        response.frame_result || {};

      state.facial.samples++;
      state.facial.lastUpdatedAt = Date.now();

      state.facial.latest = {

        frame_id:
          Number(
            response.frame_id ||
            frameId
          ),

        elapsed_ms:
          Number(
            response.elapsed_ms ||
            elapsedMs
          ),

        elapsed_second:
          Number(
            response.elapsed_second ||
            elapsedSecond
          ),

        face_detected:
          Boolean(
            frameResult.face_detected
          ),

        emotion:
          frameResult.emotion ||
          'unknown',

        confidence:
          Number(
            frameResult.model_confidence ||
            0
          ),

        inference_ms:
          Number(
            frameResult.inference_ms ||
            0
          ),

        processing_ms:
          Number(
            frameResult.processing_ms ||
            0
          ),

        reason:
          frameResult.reason || ''
      };


      if (frameResult.face_detected) {

        state.facial.status =
          `Expression active: ${
            frameResult.emotion ||
            'unknown'
          }`;

      } else {

        state.facial.status =
          'No usable face detected';
      }

    } else {

      console.error(
        'Facial-expression tracking failed:',
        facialResult.reason
      );

      state.facial.status =
        `Facial tracking paused: ${
          facialResult.reason?.message ||
          'Unknown error'
        }`;
    }


    const eyeMetricsForBuffer =
      eyeResult.status === 'fulfilled'
        ? (eyeResult.value?.metrics || null)
        : null;

    const facialMetricsForBuffer =
      facialResult.status === 'fulfilled'
        ? (facialResult.value?.frame_result || null)
        : null;

    if (state.finishing || !state.started || !state.startTime) return;

    await addFrameToCameraSecondBuffer(
      {
        participant_id: commonFrameData.participant_id,
        question_id: commonFrameData.question_id,
        task_number: commonFrameData.task_number,
        frame_id: commonFrameData.frame_id,
        elapsed_second: commonFrameData.elapsed_second,
        captured_at: commonFrameData.captured_at
      },
      eyeMetricsForBuffer,
      facialMetricsForBuffer
    );

    refreshVisionMetrics();

  } finally {

    sharedCaptureInFlight = false;

  }
}

function renderMessages() {
  if (!state.messages.length && state.selectedLLM) {
    const firstName = escapeHtml((state.participant?.full_name || 'there').trim().split(/\s+/)[0]);
    const modelName = escapeHtml(state.selectedLLM);
    const modelIcon = state.selectedLLM === 'ChatGPT' ? 'C' : state.selectedLLM === 'Ollama' ? 'O' : 'Q';
    return `<div class="model-welcome"><div class="model-welcome-icon model-${state.selectedLLM.toLowerCase()}">${modelIcon}</div><h3>Hello ${firstName}, how can I help you today?</h3><p>You are now using ${modelName}. Type your question below to get started.</p></div>`;
  }
  if (!state.messages.length) return `<div class="model-welcome"><h3>Choose your AI assistant</h3><p>Select ChatGPT, Ollama, or Groq to begin.</p></div>`;
  return state.messages.map(m=>`<div class="message ${m.role}">${m.role === 'assistant' ? renderAssistantMessage(m.content) : escapeHtml(m.content)}</div>`).join('');
}

function renderAssistantMessage(content) {
  // Escape first, then format a deliberately small Markdown subset. Code
  // fences are extracted before inline formatting so ```python never leaks
  // into the visible answer and code content cannot become HTML.
  let formatted = escapeHtml(String(content || ''));
  const codeBlocks = [];
  formatted = formatted.replace(/```([^\r\n`]*)\r?\n([\s\S]*?)```/g, (_match, language, code) => {
    const label = language.trim()
      ? `<span class="guidance-code-language">${language.trim()}</span>`
      : '';
    const index = codeBlocks.push(`<pre class="guidance-code">${label}<code>${code.trim()}</code></pre>`) - 1;
    return `@@COGNITRACK_CODE_${index}@@`;
  });
  formatted = formatted
    .replace(/^###?\s+(.+)$/gm, '<strong class="guidance-heading">$1</strong>')
    .replace(/^\s*[-*]\s+(.+)$/gm, '<span class="guidance-bullet">• $1</span>')
    .replace(/^(\d+)\.\s+(.+)$/gm, '<span class="guidance-step"><strong>$1.</strong> $2</span>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`\r\n]+)`/g, '<code>$1</code>');
  return formatted.replace(/@@COGNITRACK_CODE_(\d+)@@/g, (_match, index) => codeBlocks[Number(index)] || '');
}
function renderCompilerResult() {
  if (!state.compilerResult) return '';
  const result = state.compilerResult;
  const sections = [];
  if (result.compile_output) sections.push(`Compiler diagnostics:\n${result.compile_output}`);
  if (result.output) sections.push(`Program output:\n${result.output}`);
  const output = sections.join('\n\n') || 'Program completed with no output.';
  const failed = result.error || Number(result.exit_code ?? 0) !== 0;
  const label = result.error ? 'Compiler error' : failed ? 'Compilation / runtime result' : 'Program output';
  return `<div class="compiler-result ${failed ? 'compiler-result-error' : ''}"><strong>${label}</strong><pre>${escapeHtml(output)}</pre></div>`;
}
function bindExamEvents(q) {
  const answerEditor = document.getElementById('answer');
  document.getElementById('aiModelSelect').addEventListener('change', async event => {
    if (!event.target.value) return;
    state.selectedLLM = event.target.value;
    if (state.started) renderExam();
    else await startCurrentQuestion(q);
  });
  document.getElementById('answer').addEventListener('input', event => { state.answerDraft = event.target.value; saveParticipantState(); });
  const codeEditor = document.getElementById('codeEditor');
  if (codeEditor) {
    codeEditor.addEventListener('keydown', event => {
      if (event.key !== 'Tab') return;
      event.preventDefault();
      const indent = '  ';
      const value = codeEditor.value;
      const start = codeEditor.selectionStart;
      const end = codeEditor.selectionEnd;
      const lineStart = value.lastIndexOf('\n', Math.max(0, start - 1)) + 1;
      const lineEnd = value.indexOf('\n', end);
      const blockEnd = lineEnd === -1 ? value.length : lineEnd;
      const selectedBlock = value.slice(lineStart, blockEnd);
      const lines = selectedBlock.split('\n');
      const hasMultiLineSelection = lines.length > 1 || start !== end;

      if (event.shiftKey) {
        const updatedLines = lines.map(line => line.startsWith(indent) ? line.slice(indent.length) : line.startsWith(' ') ? line.slice(1) : line);
        const updatedBlock = updatedLines.join('\n');
        codeEditor.value = value.slice(0, lineStart) + updatedBlock + value.slice(blockEnd);
        const removedFromFirstLine = selectedBlock.length - updatedBlock.length;
        codeEditor.selectionStart = Math.max(lineStart, start - (value.slice(lineStart, start).startsWith(indent) ? indent.length : 0));
        codeEditor.selectionEnd = Math.max(codeEditor.selectionStart, end - removedFromFirstLine);
      } else if (hasMultiLineSelection) {
        const updatedBlock = lines.map(line => indent + line).join('\n');
        codeEditor.value = value.slice(0, lineStart) + updatedBlock + value.slice(blockEnd);
        codeEditor.selectionStart = start + indent.length;
        codeEditor.selectionEnd = end + indent.length * lines.length;
      } else {
        codeEditor.value = value.slice(0, start) + indent + value.slice(end);
        codeEditor.selectionStart = codeEditor.selectionEnd = start + indent.length;
      }
      state.codeDraft = codeEditor.value;
      saveParticipantState();
    });
    codeEditor.addEventListener('input', event => { state.codeDraft = event.target.value; saveParticipantState(); });
    document.getElementById('compilerLanguage').addEventListener('change', event => { state.compilerLanguage = event.target.value; renderExam(); });
    document.getElementById('compilerInput').addEventListener('input', event => { state.compilerInput = event.target.value; saveParticipantState(); });
    document.getElementById('runCode').onclick = runCode;
  }
  const sendChatButton = document.getElementById('sendChat');
  const stopChatButton = document.getElementById('stopChat');
  const chatInput = document.getElementById('chatInput');
  // Capture Backspace from the whole assessment page, including laptop
  // keyboard input after focus moves between answer, chat, and code fields.
  keyboardTracker.attach(document);
  if (sendChatButton && chatInput) {
    sendChatButton.onclick = sendChat;
    chatInput.addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });
  }
  if (stopChatButton) stopChatButton.onclick = stopChat;
  document.getElementById('submitAnswer').onclick = submitCurrentAnswer;
  document.getElementById('previousQuestion').onclick = goToPreviousQuestion;
  document.getElementById('skipQuestion').onclick = skipCurrentQuestion;
  document.getElementById('endSession').onclick = () => {
    if (state.finishing) return;
    finishAssessment(true);
  };
}

async function startCurrentQuestion(q) {
  if (!state.selectedLLM || state.started) return;
  const startTime = Date.now();
  try {
    await safePost('/questions/start', { participant_id: state.participant.participant_id, topic_id: q.topicId, question_id: q.id, question_number: state.current + 1, subquestion_number: state.subquestion + 1, question_part: q.questionPart, llm: state.selectedLLM, trial_number: state.current * questions[state.current].subquestions.length + state.subquestion + 1, started_at: new Date(startTime).toISOString() }, state.participantSessionToken);
    state.started = true;
    state.startTime = startTime;
    state.trackingActive = true;
    state.trackingStartedAt = startTime;

    // New question = new synchronized frame sequence and second-level buffers.
    sharedFrameId = 0;
    cameraSecondBuffer = null;
    behaviorSecondBuffer = null;

    completedCameraSeconds.clear();
    completedBehaviorSeconds.clear();
    multimodalSavePromises.clear();
    behaviorPromptCount = 0;
    lastBehaviorPromptAt = null;
    lastBehaviorKeyAt = null;
    lastBehaviorMousePoint = null;
    startBehaviorSecondTracking();

    state.facial.latest = null;
    state.facial.lastUpdatedAt = null;
    state.facial.status = 'Collecting facial-expression frames';
    state.vision.latest = null;
    state.vision.lastUpdatedAt = null;
    state.vision.status = 'Collecting eye-tracking frames';
    keyboardTracker.reset(startTime);
    mouseTracker.start(startTime);
    renderExam();
  } catch (error) {
    showExamError(`Unable to start question: ${error.message}`);
  }
}

function goToPreviousQuestion() {
  if (state.started || state.submitting) {
    return showExamError('Submit or end the current question before going back.');
  }
  if (state.current === 0 && state.subquestion === 0) return;
  if (state.subquestion > 0) {
    state.subquestion--;
  } else {
    state.current--;
    state.subquestion = questions[state.current].subquestions.length - 1;
  }
  const previous = [...state.answers].reverse().find(answer => answer.question_id === currentQuestion().id);
  state.selectedLLM = previous?.llm || '';
  state.answerDraft = previous?.answer || '';
  state.messages = previous?.chat_history || [];
  state.startTime = null;
  state.started = false;
  renderExam();
}

function skipCurrentQuestion() {
  if (state.started || state.submitting) {
    return showExamError('Submit or end the current question before skipping it.');
  }
  const completedLastTopic = state.current === questions.length - 1;
  const completedLastSubquestion = state.subquestion === questions[state.current].subquestions.length - 1;
  if (completedLastTopic && completedLastSubquestion) {
    state.answerDraft = '';
    state.codeDraft = '';
    state.compilerInput = '';
    state.messages = [];
    return renderNasaTlxAssessment();
  }
  if (completedLastSubquestion) {
    state.current++;
    state.subquestion = 0;
  } else {
    state.subquestion++;
  }
  state.selectedLLM = '';
  state.answerDraft = '';
  state.codeDraft = '';
  state.compilerInput = '';
  state.compilerResult = null;
  state.messages = [];
  state.started = false;
  state.startTime = null;
  renderExam();
}

async function runCode() {
  if (!state.started || state.codeRunning) return;
  const sourceCode = document.getElementById('codeEditor').value.trim();
  state.codeDraft = sourceCode;
  state.compilerInput = document.getElementById('compilerInput').value;
  if (!sourceCode) return showExamError('Write code before running it.');
  state.codeRunning = true;
  renderExam();
  try {
    state.compilerResult = await safePost('/code/run', { language: state.compilerLanguage, source_code: sourceCode, stdin: state.compilerInput }, state.participantSessionToken);
  } catch (error) {
    state.compilerResult = { error: true, output: error.message };
  } finally {
    state.codeRunning = false;
    renderExam();
  }
}

async function sendChat() {
  if (state.chatStreaming) return;
  if (!state.started) return showExamError('Select an LLM to begin the question.');
  if (!state.selectedLLM) return showExamError('Select an LLM first.');
  const input = document.getElementById('chatInput');
  const text = input.value.trim();
  if (!text) return;

  const promptSentAt = Date.now();
  const promptElapsedSecond = currentBehaviorSecond(promptSentAt);
  rolloverBehaviorSecond(promptSentAt);

  behaviorPromptCount++;

  const timeSinceLastPrompt = lastBehaviorPromptAt === null
    ? 0
    : (promptSentAt - lastBehaviorPromptAt) / 1000;

  lastBehaviorPromptAt = promptSentAt;

  if (behaviorSecondBuffer) {
    behaviorSecondBuffer.prompt_sent = true;
    behaviorSecondBuffer.prompt_length_words = text
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .length;
    behaviorSecondBuffer.prompt_count_so_far = behaviorPromptCount;
    behaviorSecondBuffer.time_since_last_prompt_seconds = roundMetric(
      timeSinceLastPrompt
    );
    behaviorSecondBuffer.prompt_sentiment =
      analyzePromptSentimentLocal(text);
  }

  state.messages.push({ role:'user', content:text });
  input.value = '';
  const q = currentQuestion();
  const payload = {
    participant_id: state.participant.participant_id,
    topic_id: q.topicId,
    question_id: q.id,
    elapsed_second: promptElapsedSecond,
    task_name: q.title,
    question_number: state.current + 1,
    subquestion_number: state.subquestion + 1,
    question_part: q.questionPart,
    trial_number: state.current * questions[state.current].subquestions.length + state.subquestion + 1,
    provider: state.selectedLLM,
    programming_language: q.answerMode === 'code' ? state.compilerLanguage : '',
    code_draft: q.answerMode === 'code' ? state.codeDraft : '',
    message: text,
    history: state.messages.map(message => ({ ...message }))
  };
  const assistantMessage = { role:'assistant', content:state.selectedLLM === 'Ollama' ? 'Ollama is answering…' : 'Searching the web…' };
  state.messages.push(assistantMessage);
  state.chatStreaming = true;
  state.chatStopRequested = false;
  state.chatAbortController = new AbortController();
  renderExam();
  let receivedToken = false;
  try {
    await safeStreamPost('/llm/chat/stream', payload, event => {
      if (event.type === 'status' && !receivedToken) assistantMessage.content = event.message;
      if (event.type === 'token') {
        if (!receivedToken) assistantMessage.content = '';
        receivedToken = true;
        assistantMessage.content += event.content;
      }
      if (event.type === 'error') throw new Error(event.message);
      const messagesElement = document.getElementById('messages');
      if (messagesElement) {
        messagesElement.innerHTML = renderMessages();
        messagesElement.scrollTop = messagesElement.scrollHeight;
      }
    }, state.participantSessionToken, state.chatAbortController.signal);
    if (!receivedToken) assistantMessage.content = 'The model completed without returning text. Please retry.';
  } catch (error) {
    if (state.chatStopRequested || error.name === 'AbortError') {
      assistantMessage.content = `${assistantMessage.content || ''}\n\nGeneration stopped.`.trim();
    } else {
      assistantMessage.role = 'error';
      assistantMessage.content = `Message failed: ${error.message}. Please retry.`;
    }
  } finally {
    state.chatStreaming = false;
    state.chatAbortController = null;
    state.chatStopRequested = false;
  }
  renderExam();
}

function stopChat() {
  if (!state.chatStreaming || !state.chatAbortController) return;
  state.chatStopRequested = true;
  state.chatAbortController.abort();
}

async function submitCurrentAnswer() {
  if (state.submitting) return;
  const answer = document.getElementById('answer').value.trim();
  if (!state.started) return showExamError('Select an LLM to begin the question.');
  if (!state.selectedLLM) return showExamError('Select an LLM first.');
  if (answer.length < 15) return showExamError('Please provide a complete answer before submitting.');
  state.submitting = true;

  const activeQuestionId = currentQuestion().id;

  // Finish the final Camera second.
  await waitForSharedCaptureIdle();
  if (sharedCaptureInFlight) {
    state.submitting = false;
    renderExam();
    showExamError('Camera analysis is still finishing. Please retry submission in a moment.');
    return;
  }
  await flushCameraSecondBuffer();

  // Finish the final Keyboard + Mouse + Prompt second.
  stopBehaviorSecondTracking();
  rolloverBehaviorSecond(Date.now());

  if (behaviorSecondBuffer) {
    const finalBehaviorSecond = behaviorSecondBuffer;
    behaviorSecondBuffer = null;
    await saveBehaviorSecond(finalBehaviorSecond);
  }

  // Save normal Camera + Behavior pairs, then preserve any second for which
  // only one component was available.
  await waitForMultimodalSaves();
  await flushUnmatchedMultimodalSeconds(activeQuestionId);

  state.answerDraft = answer;
  const q = currentQuestion();
  const record = {
    participant_id: state.participant.participant_id,
    topic_id: q.topicId,
    question_id: q.id,
    question_number: state.current + 1,
    subquestion_number: state.subquestion + 1,
    question_part: q.questionPart,
    llm: state.selectedLLM,
    trial_number: state.current * questions[state.current].subquestions.length + state.subquestion + 1,
    answer,
    paas_rating: null,
    started_at: new Date(state.startTime).toISOString(),
    submitted_at: new Date().toISOString(),
    duration_seconds: Math.round((Date.now() - state.startTime)/1000),
    chat_history: state.messages,
    interaction_summary: { ...state.tracking }
  };
  try {
    await saveKeyboardWithRetry(keyboardTracker.finalize(), 'question_submit', true);
    await mouseTracker.flush('question_submit', true);
    await safePost('/answers/submit', record, state.participantSessionToken);
  } catch (error) {
    state.submitting = false;

    if (state.started && state.startTime && state.participant) {
      behaviorSecondBuffer = null;
      startBehaviorSecondTracking();
    }

    renderExam();
    showExamError(`Answer was not saved: ${error.message}. Please retry.`);
    return;
  }
  mouseTracker.stop();
  state.answers.push(record);
  state.currentQuestionWorkloadRating = null;
  state.started = false;
  state.trackingActive = false;
  state.startTime = null;
  state.submitting = false;
  renderPerQuestionWorkloadRating(activeQuestionId, state.current + 1);
}

function renderPerQuestionWorkloadRating(questionId, taskNumber) {
  state.assessmentStage = 'per-question-rating';
  clearInterval(state.timerHandle);
  saveParticipantState();

  const q = currentQuestion();
  if (!state.currentQuestionNasaTlx) {
    state.currentQuestionNasaTlx = {};
  }
  const currentNasa = state.currentQuestionNasaTlx;
  const isComplete = NASA_TLX_DIMENSIONS.every(
    d => currentNasa[d.key] !== undefined && currentNasa[d.key] >= 1 && currentNasa[d.key] <= 10
  );

  app.innerHTML = `
    <div class="survey-screen">
      <section class="card survey-card">
        <div class="survey-kicker">Workload Rating — ${escapeHtml(questionId)}</div>
        <h1>NASA-TLX Workload Rating — ${escapeHtml(questionId)}</h1>
        <p class="survey-intro">Please rate the workload you experienced while completing the question you just submitted (<strong>${escapeHtml(q.title)}</strong>).</p>
        <div class="nasa-grid">
          ${NASA_TLX_DIMENSIONS.map(d => `
            <article class="survey-item">
              <h3>${d.label}</h3>
              <p>${d.help}</p>
              ${scaleButtons(currentNasa[d.key], d.key, '1 · Low', '10 · High')}
            </article>
          `).join('')}
        </div>
        <button class="primary" id="submitQuestionWorkloadRating" type="button" ${isComplete ? '' : 'disabled'}>Submit Rating & Continue →</button>
        <div class="error" id="questionRatingError"></div>
      </section>
    </div>
  `;

  NASA_TLX_DIMENSIONS.forEach(d => {
    document.querySelectorAll(`[data-${d.key}]`).forEach(button => {
      button.addEventListener('click', () => {
        state.currentQuestionNasaTlx[d.key] = Number(button.dataset[d.key]);
        saveParticipantState();
        renderPerQuestionWorkloadRating(questionId, taskNumber);
      });
    });
  });

  document.getElementById('submitQuestionWorkloadRating').addEventListener('click', () => {
    submitQuestionWorkloadRatingAndContinue(questionId, taskNumber);
  });
}

async function submitQuestionWorkloadRatingAndContinue(questionId, taskNumber) {
  const nasa = state.currentQuestionNasaTlx || {};
  const isComplete = NASA_TLX_DIMENSIONS.every(
    d => nasa[d.key] !== undefined && nasa[d.key] >= 1 && nasa[d.key] <= 10
  );
  if (!isComplete) return;

  const btn = document.getElementById('submitQuestionWorkloadRating');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Saving Rating…';
  }

  const errorBox = document.getElementById('questionRatingError');
  if (errorBox) errorBox.textContent = '';

  const payload = {
    participant_id: state.participant.participant_id,
    question_id: questionId,
    task_number: taskNumber,
    mental_demand: nasa.mental_demand,
    physical_demand: nasa.physical_demand,
    temporal_demand: nasa.temporal_demand,
    performance: nasa.performance,
    effort: nasa.effort,
    frustration: nasa.frustration
  };

  try {
    await safePost(
      '/questions/workload-rating',
      payload,
      state.participantSessionToken
    );
  } catch (error) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Submit Rating & Continue →';
    }
    if (errorBox) {
      errorBox.textContent = `Rating save failed: ${error.message}. Please retry.`;
    }
    return;
  }

  // Reset per-question NASA-TLX state for the next question
  state.currentQuestionNasaTlx = {};
  state.currentQuestionWorkloadRating = null;

  const completedLastSubquestion = state.subquestion === questions[state.current].subquestions.length - 1;
  const completedLastTopic = state.current === questions.length - 1;

  if (completedLastSubquestion && completedLastTopic) {
    state.submitting = false;
    state.started = false;
    state.trackingActive = false;
    state.startTime = null;
    return finishAssessment(false);
  }

  if (completedLastSubquestion) {
    state.current++;
    state.subquestion = 0;
  } else {
    state.subquestion++;
  }

  state.started = false;
  state.startTime = null;
  state.paas = null;
  state.answerDraft = '';
  state.codeDraft = '';
  state.compilerInput = '';
  state.compilerLanguage = 'java';
  state.compilerResult = null;
  state.codeRunning = false;
  state.messages = [];
  state.submitting = false;
  renderExam();
  if (state.selectedLLM) startCurrentQuestion(currentQuestion());
}

function scaleButtons(selected, attribute, lowLabel, highLabel) {
  return `<div class="survey-scale" role="radiogroup" aria-label="${attribute}">${Array.from({length:10},(_,i)=>`<button class="survey-scale-btn ${selected === i + 1 ? 'active' : ''}" data-${attribute}="${i + 1}" type="button" role="radio" aria-checked="${selected === i + 1}">${i + 1}</button>`).join('')}</div><div class="scale-labels"><span>${lowLabel}</span><span>${highLabel}</span></div>`;
}

function renderNasaTlxAssessment() {
  return finishAssessment(false);
}

function renderQuestionWorkloadAssessment() {
  return finishAssessment(false);
}

async function finishAssessment(endedEarly) {
  if (state.finishing) return;
  state.finishing = true;

  const activeQuestionId =
    state.started
      ? currentQuestion().id
      : null;

  stopSharedTrackingCapture();
  state.trackingActive = false;

  // Preserve the last in-flight Camera frame and final partial second.
  await waitForSharedCaptureIdle();
  await flushCameraSecondBuffer();

  // Preserve the final partial Keyboard + Mouse + Prompt second.
  stopBehaviorSecondTracking();

  if (behaviorSecondBuffer) {
    const finalBehaviorSecond = behaviorSecondBuffer;
    behaviorSecondBuffer = null;
    await saveBehaviorSecond(finalBehaviorSecond);
  }

  await waitForMultimodalSaves();

  if (activeQuestionId) {
    await flushUnmatchedMultimodalSeconds(activeQuestionId);
  }

  const endButton = document.getElementById('endSession');
  if (endButton) {
    endButton.disabled = true;
    endButton.textContent = 'Ending Session…';
  }
  clearInterval(state.timerHandle);
  const payload = {
    participant: state.participant,
    session_started_at: state.sessionStart,
    session_ended_at: new Date().toISOString(),
    ended_early: endedEarly,
    answers: state.answers,
    interaction_summary: state.tracking
  };
  let completionError = '';
  try {
    if (endedEarly && state.started && state.participant) {
      try {
        await saveKeyboardWithRetry(keyboardTracker.finalize(), 'session_end', true);
      } catch (error) {
        console.warn('Final keyboard tracking save failed:', error);
      }
      try {
        await mouseTracker.flush('session_end', true);
      } catch (error) {
        console.warn('Final mouse tracking save failed:', error);
      } finally {
        mouseTracker.stop();
      }
    }
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        await safePost('/sessions/complete', payload, state.participantSessionToken);
        completionError = '';
        break;
      } catch (error) {
        completionError = error.message;
        if (attempt < 2) await new Promise(resolve => setTimeout(resolve, 500));
      }
    }
  } catch (error) {
    completionError = error.message;
  }
  if (completionError) {
    localStorage.setItem('cognitrack_pending_session', JSON.stringify(payload));
    state.finishing = false;
    stopVisionCamera();
    app.innerHTML = `<div class="success-screen"><div class="card success-card"><div class="success-icon">!</div><h1>Final save needs a retry</h1><p style="color:var(--muted);font-size:18px">Participant ID: ${escapeHtml(String(state.participant?.participant_id || 'Unknown'))}</p><p>The server did not confirm the final save: ${escapeHtml(completionError)}</p><button class="primary" id="retryCompletion" type="button">Retry Final Save</button></div></div>`;
    document.getElementById('retryCompletion').onclick = () => finishAssessment(endedEarly);
    return;
  }
  localStorage.removeItem('cognitrack_pending_session');
  clearParticipantState();
  stopVisionCamera();
  localStorage.setItem('cognitrack_last_session', JSON.stringify(payload));
  if (endedEarly) {
    const candidateId = escapeHtml(state.participant?.participant_id || 'Not assigned');
    const heading = completionError ? 'Session Ended' : 'Session Ended Successfully';
    const statusMessage = completionError
      ? `Your session has ended, but the final save could not be confirmed: ${escapeHtml(completionError)}`
      : 'Your session has ended successfully. Your completed responses have been saved.';
    app.innerHTML = `<div class="success-screen"><div class="card success-card"><div class="success-icon">✓</div><h1>${heading}</h1><p style="color:var(--muted);font-size:18px"><strong>Candidate ID:</strong> ${candidateId}</p><p>${statusMessage}</p><p style="color:var(--muted)">Returning to the login page in a few seconds.</p><button class="primary" id="restart" type="button">Return to Login Now</button></div></div>`;
    let returnedToLogin = false;
    const returnToLogin = () => {
      if (returnedToLogin) return;
      returnedToLogin = true;
      resetParticipantSession();
      renderLogin();
    };
    document.getElementById('restart').onclick = returnToLogin;
    window.setTimeout(returnToLogin, 3500);
    return;
  }
  app.innerHTML = `<div class="success-screen"><div class="card success-card"><div class="success-icon">✓</div><h1>${endedEarly ? 'Session Ended' : 'Assessment Submitted Successfully'}</h1><p style="color:var(--muted);font-size:18px">Participant ID: ${state.participant.participant_id}</p><p>${endedEarly ? 'Your completed responses have been saved.' : 'All three main questions and three related sub-questions are saved.'}</p><button class="primary" id="restart">Return to Login</button></div></div>`;
  if (completionError) {
    app.innerHTML = `<div class="success-screen"><div class="card success-card"><div class="success-icon">!</div><h1>Session Ended</h1><p style="color:var(--muted);font-size:18px">Participant ID: ${escapeHtml(state.participant.participant_id)}</p><p>You have been logged out. The server could not confirm the final save: ${escapeHtml(completionError)}</p><button class="primary" id="restart">Return to Login</button></div></div>`;
  }
  let returnedToLogin = false;
  const returnToLogin = () => {
    if (returnedToLogin) return;
    returnedToLogin = true;
    resetParticipantSession();
    renderLogin();
  };
  document.getElementById('restart').onclick = returnToLogin;
  window.setTimeout(returnToLogin, completionError ? 5000 : 2500);
}

function startDisplayTimer() {
  clearInterval(state.timerHandle);
  const timer = document.getElementById('timer');
  const render = () => {
    if (!timer) return;
    const remaining = Math.max(0, Math.ceil(((state.assessmentDeadline || Date.now()) - Date.now()) / 1000));
    const hours = Math.floor(remaining / 3600);
    const minutes = Math.floor((remaining % 3600) / 60);
    const seconds = remaining % 60;
    timer.textContent = `${String(hours).padStart(2,'0')}:${String(minutes).padStart(2,'0')}:${String(seconds).padStart(2,'0')}`;
    refreshVisionMetrics();
    timer.classList.toggle('time-up', remaining === 0);
    timer.title = remaining === 0 ? 'Assessment time has ended.' : 'Time remaining for the assessment';
    if (remaining === 0 && !state.timeLimitReached) {
      state.timeLimitReached = true;
      clearInterval(state.timerHandle);
      finishAssessment(true);
    }
  };
  render();
  state.timerHandle = setInterval(render,1000);
}
function showExamError(msg) { const el = document.getElementById('examError'); if (el) el.textContent = msg; }
function escapeHtml(s) { return s.replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#039;','"':'&quot;'}[c])); }
async function safePost(path, body, token='') {
  return safeJsonRequest('POST', path, body, token);
}

async function safeStreamPost(path, body, onEvent, token='', signal) {
  const headers = {'Content-Type':'application/json'};
  if (token) headers.Authorization = `Bearer ${token}`;
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { method:'POST', headers, body:JSON.stringify(body), signal });
  } catch (_error) {
    throw new Error('the server is unavailable');
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `server returned HTTP ${response.status}`);
  }
  if (!response.body) throw new Error('streaming is not supported by this browser');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const {value, done} = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), {stream:!done});
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) if (line.trim()) onEvent(JSON.parse(line));
    if (done) break;
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer));
}

async function safePut(path, body, token='') {
  return safeJsonRequest('PUT', path, body, token);
}

async function safeJsonRequest(method, path, body, token='') {
  const headers = {'Content-Type':'application/json'};
  if (token) headers.Authorization = `Bearer ${token}`;
  let res;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      res = await fetch(`${API_BASE_URL}${path}`, { method, headers, body:JSON.stringify(body) });
      break;
    } catch (_error) {
      if (attempt < 2) await new Promise(resolve => setTimeout(resolve, 400));
    }
  }
  if (!res) throw new Error(`cannot connect to the local server. Reload ${window.location.origin}/ and try again.`);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `server returned HTTP ${res.status}`);
  return data;
}

function saveKeyboardMeasurements(measurements, saveReason, isFinal) {
  const q = currentQuestion();
  return safePut('/keyboard', {
    participant_id: state.participant.participant_id,
    question_id: q.id,
    question_category: q.category,
    ...measurements,
    is_final: isFinal
  }, state.participantSessionToken);
}

function saveMouseMeasurements(measurements) {
  const q = currentQuestion();
  return safePut('/mouse', {
    participant_id: state.participant.participant_id,
    question_id: q.id,
    question_category: q.category,
    scroll_up_count: measurements.scroll_up_count,
    scroll_down_count: measurements.scroll_down_count,
    scroll_timestep_count: measurements.scroll_timestep_count,
    scroll_event_timestamps: measurements.scroll_event_timestamps,
    mouse_move_count: measurements.mouse_move_count,
    cursor_distance_px: measurements.cursor_distance_px
  }, state.participantSessionToken);
}

async function saveKeyboardWithRetry(measurements, saveReason, isFinal) {
  try {
    return await saveKeyboardMeasurements(measurements, saveReason, isFinal);
  } catch (_firstError) {
    await new Promise(resolve => setTimeout(resolve, 500));
    return saveKeyboardMeasurements(measurements, saveReason, isFinal);
  }
}



function renderDashboardLoginChoices() {
  app.innerHTML = `
    <div class="role-page">
      <header class="topbar">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>Dashboard Access</small></div></div>
        ${themeToggleMarkup()}
        <button class="secondary" id="backToParticipant" type="button">← Participant Login</button>
      </header>
      <main class="role-login-wrap">
        <section class="card role-login-card dashboard-choice-card">
          <div class="role-shield">D</div>
          <div class="eyebrow">SECURE DASHBOARD ACCESS</div>
          <h2>Select User Type</h2>
          <p>Choose the user view you want to open.</p>
          <div class="dashboard-choice-actions">
            <button class="primary" id="individualDashboardBtn" type="button">Individual User</button>
            <button class="secondary" id="groupDashboardBtn" type="button">Group User</button>
          </div>
        </section>
      </main>
    </div>`;
  document.getElementById('backToParticipant').onclick = renderLogin;
  document.getElementById('individualDashboardBtn').onclick = () => {
    sessionStorage.setItem(DASHBOARD_MODE_STORAGE_KEY, 'individual');
    sessionStorage.removeItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
    renderIndependentDashboard('individual');
  };
  document.getElementById('groupDashboardBtn').onclick = () => {
    sessionStorage.setItem(DASHBOARD_MODE_STORAGE_KEY, 'group');
    sessionStorage.removeItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
    renderIndependentDashboard('group');
  };
}

function renderDashboardCredentialLogin() {
  const title = 'Dashboard Login';
  app.innerHTML = `
    <div class="role-page">
      <header class="topbar">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>${title}</small></div></div>
        ${themeToggleMarkup()}
        <button class="secondary" id="backToParticipant" type="button">← Participant Login</button>
      </header>
      <main class="role-login-wrap">
        <form id="dashboardCredentialForm" class="card role-login-card">
          <div class="role-shield">D</div>
          <div class="eyebrow">SECURE DASHBOARD ACCESS</div>
          <h2>${title}</h2>
          <p>Authenticate once to unlock the Individual User and Group User dashboards.</p>
          <div class="field"><label>Username</label><input id="dashboardUsername" autocomplete="username" required placeholder="Enter username" /></div>
          <div class="field"><label>Password</label><input id="dashboardPassword" type="password" autocomplete="current-password" required placeholder="Enter password" /></div>
          <button class="primary" type="submit">Open Dashboard</button>
          <div class="error" id="dashboardLoginError"></div>
        </form>
      </main>
    </div>`;
  document.getElementById('backToParticipant').onclick = renderLogin;
  document.getElementById('dashboardCredentialForm').onsubmit = async event => {
    event.preventDefault();
    const errorBox = document.getElementById('dashboardLoginError');
    errorBox.textContent = '';
    try {
      const response = await fetch(`${API_BASE_URL}/auth/dashboard/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: document.getElementById('dashboardUsername').value.trim(),
          password: document.getElementById('dashboardPassword').value
        })
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok || !result.success) {
        errorBox.textContent = result.detail || `Dashboard login failed (HTTP ${response.status}).`;
        return;
      }
      state.authToken = result.access_token;
      state.authRole = result.role;
      sessionStorage.setItem('cognitrack_auth_token', result.access_token);
      sessionStorage.setItem('cognitrack_auth_role', result.role);
      renderDashboardLoginChoices();
    } catch (_error) {
      errorBox.textContent = `Backend is not running at ${window.location.origin}.`;
    }
  };
}

function renderIndependentDashboard(mode) {
  sessionStorage.setItem(DASHBOARD_MODE_STORAGE_KEY, mode);
  const title = mode === 'group' ? 'Group User Dashboard' : 'Individual User Dashboard';
  const description = mode === 'group'
    ? 'Aggregated participant performance, completion, status, and time insights.'
    : 'Select any participant to view their specific session data.';
  app.innerHTML = `<div class="role-page"><header class="topbar"><div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>${title}</small></div></div><div class="role-actions"><span class="badge">● Dashboard authenticated</span><button class="danger-btn" id="dashboardLogout" type="button">Logout</button></div></header><main class="dashboard-wrap"><section class="dashboard-heading"><div><div class="eyebrow">${mode.toUpperCase()} VIEW</div><h2>${title}</h2><p>${description}</p></div><button class="secondary" id="refreshIndependentDashboard" type="button">Refresh</button></section><div id="independentDashboardContent"><article class="card panel">Loading dashboard data…</article></div></main></div>`;
  document.getElementById('dashboardLogout').onclick = () => {
    clearInterval(dashboardTimer);
    const token = state.authToken;
    state.authToken = '';
    state.authRole = '';
    sessionStorage.removeItem('cognitrack_auth_token');
    sessionStorage.removeItem('cognitrack_auth_role');
    sessionStorage.removeItem(DASHBOARD_MODE_STORAGE_KEY);
    sessionStorage.removeItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
    safePost('/auth/logout', {}, token).catch(() => {});
    renderLogin();
  };
  document.getElementById('refreshIndependentDashboard').onclick = () => loadIndependentDashboard(mode);
  loadIndependentDashboard(mode);
  clearInterval(dashboardTimer);
  dashboardTimer = setInterval(() => loadIndependentDashboard(mode), 5000);
}

async function loadIndependentDashboard(mode) {
  const container = document.getElementById('independentDashboardContent');
  if (!container || !state.authToken) return;
  try {
    const response = await fetch(`${API_BASE_URL}/dashboard/overview`, { headers: { Authorization: `Bearer ${state.authToken}` } });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    container.innerHTML = mode === 'group' ? renderGroupUserDashboard(data) : renderIndividualUserDirectory(data);
    container.querySelectorAll('[data-individual-participant]').forEach(button => {
      button.onclick = () => openDashboardParticipant(button.dataset.individualParticipant, mode);
    });
    const savedParticipant = sessionStorage.getItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
    if (savedParticipant && mode === 'individual' && !container.querySelector('.individual-user-detail')) {
      await openDashboardParticipant(savedParticipant, mode);
    }
  } catch (error) {
    container.innerHTML = `<article class="card panel error">Dashboard unavailable: ${escapeHtml(error.message)}</article>`;
  }
}

function renderIndividualUserDirectory(data) {
  const users = data.stored_results || [];
  return `<article class="card panel individual-user-directory"><div class="section-label">INDIVIDUAL USERS</div><p>Select a participant to view their specific session information.</p>${users.length ? `<div class="monitor-table"><table><thead><tr><th>Participant ID</th><th>Status</th><th>Time spent</th><th>Minutes</th><th>Answers</th><th>Open</th></tr></thead><tbody>${users.map(renderIndividualUserRow).join('')}</tbody></table></div>` : '<p>No participants have started an assessment yet.</p>'}</article>`;
}

function renderGroupUserDashboard(data) {
  const summary = data.summary || {};
  const users = data.stored_results || [];
  const totalMinutes = users.reduce((total, user) => total + Number(user.time_spent_minutes || 0), 0);
  const averageMinutes = users.length ? (totalMinutes / users.length).toFixed(1) : '0.0';
  return `<section class="monitor-summary admin-summary"><article class="card"><small>Total users</small><strong>${Number(summary.total_participants || 0)}</strong></article><article class="card"><small>Online now</small><strong>${users.filter(user => user.session_status === 'online').length}</strong></article><article class="card"><small>Ended sessions</small><strong>${users.filter(user => user.session_status === 'ended').length}</strong></article><article class="card"><small>Average solve time</small><strong>${averageMinutes} min</strong></article></section><article class="card panel individual-user-directory"><div class="section-label">GROUP OVERVIEW</div><p>Aggregated user status and task-solving time from PostgreSQL.</p><div class="monitor-table"><table><thead><tr><th>Participant ID</th><th>Status</th><th>Time spent</th><th>Progress</th><th>Data</th></tr></thead><tbody>${users.map(user => `<tr><td><strong>${escapeHtml(String(user.participant_id || '—'))}</strong></td><td><span class="participant-status ${user.session_status === 'online' ? 'online' : user.session_status === 'ended' ? 'ended' : 'not-started'}">${escapeHtml(String(user.session_status || 'not started'))}</span></td><td>${formatDuration(user.time_spent_seconds)}</td><td>${Number(user.progress_percent || 0).toFixed(1)}%</td><td><button class="secondary compact-action" type="button" data-individual-participant="${escapeHtml(String(user.participant_id || ''))}">Open data</button></td></tr>`).join('')}</tbody></table></div></article>`;
}

function renderStandaloneIndividualUserPage(data, participantId, mode) {
  const item = (data.stored_results || []).find(row => String(row.participant_id) === String(participantId));
  const container = document.getElementById('independentDashboardContent');
  if (!container || !item) return;
  const status = String(item.session_status || 'not started');
  const statusClass = status === 'online' ? 'online' : status === 'ended' ? 'ended' : 'not-started';
  container.innerHTML = `<article class="card panel individual-user-detail"><div class="detail-page-heading"><div><div class="section-label">INDIVIDUAL USER</div><h3>${escapeHtml(String(item.full_name || 'Unknown participant'))}</h3><p>Participant ID: <strong>${escapeHtml(String(item.participant_id || '—'))}</strong></p></div><button class="secondary" id="backToIndependentUsers" type="button">Back to users</button></div><section class="individual-metrics"><article class="card"><small>Session status</small><strong class="participant-status ${statusClass}">${escapeHtml(status)}</strong></article><article class="card"><small>Time spent solving</small><strong>${formatDuration(item.time_spent_seconds)}</strong><span>${Number(item.time_spent_minutes || 0).toFixed(1)} minutes</span></article><article class="card"><small>Answers submitted</small><strong>${Number(item.answers_submitted || 0)}</strong></article><article class="card"><small>Progress</small><strong>${Number(item.progress_percent || 0).toFixed(1)}%</strong></article></section><div class="individual-profile-grid"><div><small>Domain</small><strong>${escapeHtml(String(item.domain || '—'))}</strong></div><div><small>Age group</small><strong>${escapeHtml(String(item.age_group || '—'))}</strong></div><div><small>AI familiarity</small><strong>${escapeHtml(String(item.ai_familiarity || '—'))}</strong></div></div></article>`;
  document.getElementById('backToIndependentUsers').onclick = () => loadIndependentDashboard(mode);
}

async function openDashboardParticipant(participantId, mode) {
  const container = document.getElementById('independentDashboardContent');
  if (!container) return;
  sessionStorage.setItem(DASHBOARD_MODE_STORAGE_KEY, mode);
  sessionStorage.setItem(DASHBOARD_PARTICIPANT_STORAGE_KEY, participantId);
  container.innerHTML = '<article class="card panel">Loading participant data from PostgreSQL…</article>';
  try {
    const response = await fetch(`${API_BASE_URL}/dashboard/participant/${encodeURIComponent(participantId)}`, { headers: { Authorization: `Bearer ${state.authToken}` } });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    container.innerHTML = renderDashboardParticipantDetail(data);
    document.getElementById('backToIndependentUsers').onclick = () => {
      sessionStorage.removeItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
      loadIndependentDashboard(mode);
    };
  } catch (error) {
    container.innerHTML = `<article class="card panel error">Participant data unavailable: ${escapeHtml(error.message)}<br><br><button class="secondary" id="backToIndependentUsers">Back to users</button></article>`;
    document.getElementById('backToIndependentUsers').onclick = () => {
      sessionStorage.removeItem(DASHBOARD_PARTICIPANT_STORAGE_KEY);
      loadIndependentDashboard(mode);
    };
  }
}

function renderDashboardParticipantDetail(data) {
  const participant = data.participant || {};
  const sessions = data.sessions || [];
  const answers = data.answers || [];
  const nasa = data.nasa_tlx?.[0] || {};
  const tracking = data.tracking_summary || {};
  const ratingFields = ['mental_demand', 'physical_demand', 'temporal_demand', 'performance', 'effort', 'frustration', 'overall_score'];
  return `<article class="card panel individual-user-detail"><div class="detail-page-heading"><div><div class="section-label">INDIVIDUAL USER DATA</div><h3>${escapeHtml(String(participant.full_name || 'Unknown participant'))}</h3><p>Participant ID: <strong>${escapeHtml(String(participant.participant_id || '—'))}</strong></p></div><button class="secondary" id="backToIndependentUsers" type="button">Back to users</button></div><div class="individual-profile-grid"><div><small>Age group</small><strong>${escapeHtml(String(participant.age_group || '—'))}</strong></div><div><small>Domain</small><strong>${escapeHtml(String(participant.domain || '—'))}</strong></div><div><small>AI familiarity</small><strong>${escapeHtml(String(participant.ai_familiarity || '—'))}</strong></div><div><small>Answers</small><strong>${answers.length}</strong></div></div><div class="section-label">Session records</div><div class="monitor-table"><table><thead><tr><th>Event</th><th>Started</th><th>Ended</th><th>Duration</th></tr></thead><tbody>${sessions.map(row => `<tr><td>${escapeHtml(String(row.event || '—'))}</td><td>${escapeHtml(String(row.session_started_at || '—'))}</td><td>${escapeHtml(String(row.session_ended_at || '—'))}</td><td>${escapeHtml(String(row.duration_seconds || 0))} sec</td></tr>`).join('') || '<tr><td colspan="4">No session records.</td></tr>'}</tbody></table></div><div class="section-label">NASA-TLX</div><div class="individual-profile-grid">${ratingFields.map(key => `<div><small>${key.replaceAll('_', ' ')}</small><strong>${escapeHtml(String(nasa[key] ?? '—'))}</strong></div>`).join('')}</div><div class="section-label">Tracking records</div><div class="individual-profile-grid">${Object.entries(tracking).map(([key, value]) => `<div><small>${escapeHtml(key.replaceAll('_', ' '))}</small><strong>${Number(value || 0)}</strong></div>`).join('') || '<div><small>No tracking records yet.</small></div>'}</div><div class="section-label">Submitted answers</div><div class="monitor-table"><table><thead><tr><th>Question</th><th>LLM</th><th>Duration</th><th>Submitted</th></tr></thead><tbody>${answers.map(row => `<tr><td>${escapeHtml(String(row.question_id || '—'))}</td><td>${escapeHtml(String(row.llm || '—'))}</td><td>${escapeHtml(String(row.duration_seconds || 0))} sec</td><td>${escapeHtml(String(row.submitted_at || '—'))}</td></tr>`).join('') || '<tr><td colspan="4">No answers submitted.</td></tr>'}</tbody></table></div></article>`;
}

function renderRoleLogin(role, dashboardMode = 'individual') {
  const roleName = role === 'admin' ? 'Admin' : 'Host';
  app.innerHTML = `
    <div class="role-page">
      <header class="topbar">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>${roleName} Portal</small></div></div>
        ${themeToggleMarkup()}
        <button class="secondary" id="backToParticipant">← Participant Login</button>
      </header>
      <main class="role-login-wrap">
        <form id="roleLoginForm" class="card role-login-card">
          <div class="role-shield">${role === 'admin' ? 'A' : 'H'}</div>
          <div class="eyebrow">SECURE ${roleName.toUpperCase()} ACCESS</div>
          <h2>${roleName} Login</h2>
          <p>Enter your authorized ${roleName.toLowerCase()} credentials.</p>
          <div class="field"><label>Username</label><input id="roleUsername" autocomplete="username" required placeholder="Enter username" /></div>
          <div class="field"><label>Password</label><input id="rolePassword" type="password" autocomplete="current-password" required placeholder="Enter password" /></div>
          <button class="primary" type="submit">Login to ${roleName} Portal</button>
          <div class="error" id="roleLoginError"></div>
        </form>
      </main>
    </div>`;

  document.getElementById('backToParticipant').onclick = renderLogin;
  document.getElementById('roleLoginForm').addEventListener('submit', async event => {
    event.preventDefault();
    const errorBox = document.getElementById('roleLoginError');
    errorBox.textContent = '';
    let result;
    try {
      const response = await fetch(`${API_BASE_URL}/auth/${role}/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: document.getElementById('roleUsername').value.trim(),
          password: document.getElementById('rolePassword').value
        })
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        errorBox.textContent = data.detail || `Login failed (HTTP ${response.status}).`;
        return;
      }
      result = data;
    } catch (error) {
    errorBox.textContent = `Backend is not running at ${window.location.origin}. Start the local server and try again.`;
      return;
    }
    if (!result?.success) {
      errorBox.textContent = 'Authentication failed. Please try again.';
      return;
    }
    state.authToken = result.access_token;
    state.authRole = result.role;
    sessionStorage.setItem('cognitrack_auth_token', result.access_token);
    sessionStorage.setItem('cognitrack_auth_role', result.role);
    renderRoleDashboard(result.role, role === 'admin' ? dashboardMode : 'individual');
  });
}

function renderRoleDashboard(role, dashboardMode = 'individual') {
  const roleName = role === 'admin' ? 'Admin' : 'Host';
  const dashboardTitle = role === 'admin' ? 'Administrator Data Dashboard' : 'Host Data Console';
  const dashboardDescription = role === 'admin'
    ? 'Platform-wide participant, session, answer, chat, eye, facial, mouse, keyboard, and prompting information.'
    : 'Review participant progress and the five supported cognitive-load signals.';
  app.innerHTML = `
    <div class="role-page">
      <header class="topbar">
        <div class="brand"><div class="logo">C</div><div><h1>CogniTrack <span style="color:#38dd9a">AI</span></h1><small>${roleName} Dashboard</small></div></div>
        ${themeToggleMarkup()}
        <div class="role-actions"><span class="badge">● ${roleName} authenticated</span><button class="danger-btn" id="roleLogout" type="button">Logout</button></div>
      </header>
      <main class="dashboard-wrap">
        <section class="dashboard-heading"><div><div class="eyebrow">${roleName.toUpperCase()} PORTAL</div><h2>${dashboardTitle}</h2><p>${dashboardDescription}</p></div><button class="secondary" id="refreshDashboard">Refresh</button></section>
        <div id="dashboardContent"><article class="card panel">Loading live participant data…</article></div>
      </main>
    </div>`;
  document.getElementById('roleLogout').onclick = () => {
    clearInterval(dashboardTimer);
    const token = state.authToken;
    state.authToken = '';
    state.authRole = '';
    sessionStorage.removeItem('cognitrack_auth_token');
    sessionStorage.removeItem('cognitrack_auth_role');
    renderLogin();
    // Do not make navigation depend on the server response. The local session
    // is cleared immediately; revoke the server token in the background.
    safePost('/auth/logout', {}, token).catch(() => {});
  };
  document.getElementById('refreshDashboard').onclick = refreshDashboard;
  refreshDashboard();
  clearInterval(dashboardTimer);
  dashboardTimer = setInterval(refreshDashboard, 5000);
}

async function refreshDashboard() {
  const container = document.getElementById('dashboardContent');
  if (!container || !state.authToken) return;
  try {
    const response = await fetch(`${API_BASE_URL}/dashboard/overview`, {
      headers: { Authorization: `Bearer ${state.authToken}` }
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    const summary = data.summary;
    const participants = data.participants || [];
    if (data.role === 'host') {
      container.innerHTML = `
      <section class="monitor-summary">
        <article class="card"><small>Total participants</small><strong>${summary.total_participants}</strong></article>
        <article class="card"><small>Active now</small><strong>${summary.active_participants}</strong></article>
        <article class="card"><small>Need attention</small><strong>${summary.participants_needing_attention}</strong></article>
        <article class="card"><small>Answers submitted</small><strong>${summary.answers_submitted}</strong></article>
      </section>
      <section class="monitor-layout">
        <article class="card panel monitor-table-card">
          <div class="section-label">Live Participant Activity</div>
          ${participants.length ? `<div class="monitor-table"><table><thead><tr><th>Participant ID</th><th>Status</th><th>Progress</th><th>Time in application</th></tr></thead><tbody>${participants.map(renderHostParticipantRow).join('')}</tbody></table></div>` : '<p>No participant has started an assessment yet.</p>'}
        </article>
      </section>`;
    } else {
      container.innerHTML = renderAdminAnalytics(data);
      container.querySelectorAll('[data-admin-export]').forEach(button => {
        button.onclick = () => downloadTrackingExport(button.dataset.adminExport);
      });
      container.querySelectorAll('[data-admin-dataset]').forEach(button => {
        button.onclick = () => openAdminDataPage(button.dataset.adminDataset);
      });
      container.querySelectorAll('[data-individual-participant]').forEach(button => {
        button.onclick = () => renderIndividualUserPage(data, button.dataset.individualParticipant);
      });

      const validationButton =
        container.querySelector('[data-admin-validation]');

      if (validationButton) {
        validationButton.onclick =
          openDatasetValidationPage;
      }
      const participantGraphButton = container.querySelector('[data-toggle-participants]');
      if (participantGraphButton) {
        participantGraphButton.onclick = () => {
          const graph = container.querySelector('#participantCountGraph');
          const hidden = graph.hasAttribute('hidden');
          graph.toggleAttribute('hidden', !hidden);
          participantGraphButton.textContent = hidden ? 'Hide participant graph' : 'Show participant graph';
        };
      }
      const storedResultsButton = container.querySelector('[data-toggle-results]');
      if (storedResultsButton) {
        storedResultsButton.onclick = () => {
          const table = container.querySelector('#storedParticipantTable');
          const hidden = table.hasAttribute('hidden');
          table.toggleAttribute('hidden', !hidden);
          storedResultsButton.textContent = hidden ? 'Hide participant details' : 'View participant details';
        };
      }
    }
  } catch (error) {
    container.innerHTML = `<article class="card panel error">Dashboard unavailable: ${escapeHtml(error.message)}</article>`;
  }
}

function renderAdminAnalytics(data) {
  const summary = data.summary;
  const storedResults = data.stored_results || [];
  return `<section class="monitor-summary admin-summary">
      <article class="card"><small>Stored participants</small><strong>${summary.total_participants}</strong></article>
      <article class="card"><small>Submitted answers</small><strong>${summary.answers_submitted}</strong></article>
      <article class="card"><small>Completed sessions</small><strong>${summary.completed_sessions}</strong></article>
      <article class="card"><small>LLM chat messages</small><strong>${summary.chat_messages}</strong></article>
      <article class="card"><small>Second-level rows</small><strong>${summary.multimodal_second_rows || 0}</strong></article>
      <article class="card"><small>Question summaries</small><strong>${summary.question_summary_rows || 0}</strong></article>
    </section>
    <section class="admin-chart-grid">
      <article class="card panel participant-graph-card">
        <div class="section-label">Participant Count</div>
        <p>View the number of stored users in the assessment database.</p>
        <button class="secondary" data-toggle-participants>Show participant graph</button>
        <div id="participantCountGraph" hidden>${renderBarChart({'Stored users': summary.total_participants})}</div>
      </article>
    </section>
    <article class="card panel individual-user-directory">
      <div class="section-label">INDIVIDUAL USERS</div>
      <p>Select a participant to view their specific session information.</p>
      ${storedResults.length ? `<div class="monitor-table"><table><thead><tr><th>Participant ID</th><th>Status</th><th>Time spent</th><th>Minutes</th><th>Answers</th><th>Open</th></tr></thead><tbody>${storedResults.map(renderIndividualUserRow).join('')}</tbody></table></div>` : '<p>No participants have started an assessment yet.</p>'}
    </article>
    <article class="card panel admin-export-panel">
      <div class="section-label">Tracking Tables</div>
      <p>Each table shows only the fields relevant to that tracking component.</p>
      <div class="admin-export-buttons">
        <button class="secondary" data-admin-dataset="eye-tracking">Eye Tracking Table</button>
        <button class="secondary" data-admin-dataset="facial-expression">Facial Expression Table</button>
        <button class="secondary" data-admin-dataset="keyboard">Keyboard Table</button>
        <button class="secondary" data-admin-dataset="mouse">Mouse/Cursor Table</button>
        <button class="secondary" data-admin-dataset="prompt-tracking">Prompt Tracking Table</button>
        <button class="secondary" data-admin-dataset="multimodal-second">Multimodal Second-Level Table</button>
        <button class="secondary" data-admin-dataset="question-features">Question-Level Features Table</button>
        <button class="secondary" data-admin-dataset="nasa-tlx">NASA-TLX Ratings Table</button>
      </div>

      <div class="section-label">Final Dataset Validation</div>
      <p>Validate duplicate keys, ratios, identifiers, prompt consistency, and signal availability before ML training.</p>
      <div class="admin-export-buttons">
        <button class="secondary" data-admin-validation>Run Dataset Validation</button>
      </div>

      <div class="section-label">Download Tracking CSV Files</div>
      <p>Export tracking records from PostgreSQL for analysis.</p>
      <div class="admin-export-buttons">
        <button class="secondary" data-admin-export="mouse">Download Mouse Tracking CSV</button>
        <button class="secondary" data-admin-export="keyboard">Download Keyboard Tracking CSV</button>
        <button class="secondary" data-admin-export="eye">Download Eye Tracking CSV</button>
        <button class="secondary" data-admin-export="facial">Download Facial Expression CSV</button>
        <button class="secondary" data-admin-export="prompt">Download Prompt Tracking CSV</button>
        <button class="secondary" data-admin-export="multimodal-second-level">Download Multimodal Second-Level CSV</button>
        <button class="secondary" data-admin-export="question-level-features">Download Question-Level Features CSV</button>
        <button class="secondary" data-admin-export="nasa-tlx">Download NASA-TLX CSV</button>
      </div>
    </article>
    `;
}

function renderIndividualUserRow(item) {
  const status = String(item.session_status || 'not started');
  const statusClass = status === 'online' ? 'online' : status === 'ended' ? 'ended' : 'not-started';
  return `<tr>
    <td><strong>${escapeHtml(String(item.participant_id || '—'))}</strong><br><small>${escapeHtml(String(item.full_name || 'Unknown participant'))}</small></td>
    <td><span class="participant-status ${statusClass}">${escapeHtml(status)}</span></td>
    <td><strong>${formatDuration(item.time_spent_seconds)}</strong></td>
    <td>${Number(item.time_spent_minutes || 0).toFixed(1)} min</td>
    <td>${Number(item.answers_submitted || 0)}</td>
    <td><button class="secondary compact-action" type="button" data-individual-participant="${escapeHtml(String(item.participant_id || ''))}">View user</button></td>
  </tr>`;
}

function renderIndividualUserPage(data, participantId) {
  const item = (data.stored_results || []).find(row => String(row.participant_id) === String(participantId));
  const container = document.getElementById('dashboardContent');
  if (!container || !item) return;
  const status = String(item.session_status || 'not started');
  const statusClass = status === 'online' ? 'online' : status === 'ended' ? 'ended' : 'not-started';
  container.innerHTML = `<article class="card panel individual-user-detail">
    <div class="detail-page-heading"><div><div class="section-label">INDIVIDUAL USER</div><h3>${escapeHtml(String(item.full_name || 'Unknown participant'))}</h3><p>Participant ID: <strong>${escapeHtml(String(item.participant_id || '—'))}</strong></p></div><button class="secondary" id="backToIndividualUsers" type="button">Back to users</button></div>
    <section class="individual-metrics">
      <article class="card"><small>Session status</small><strong class="participant-status ${statusClass}">${escapeHtml(status)}</strong></article>
      <article class="card"><small>Time spent solving</small><strong>${formatDuration(item.time_spent_seconds)}</strong><span>${Number(item.time_spent_minutes || 0).toFixed(1)} minutes</span></article>
      <article class="card"><small>Answers submitted</small><strong>${Number(item.answers_submitted || 0)}</strong></article>
      <article class="card"><small>Progress</small><strong>${Number(item.progress_percent || 0).toFixed(1)}%</strong></article>
    </section>
    <div class="individual-profile-grid"><div><small>Domain</small><strong>${escapeHtml(String(item.domain || '—'))}</strong></div><div><small>Age group</small><strong>${escapeHtml(String(item.age_group || '—'))}</strong></div><div><small>AI familiarity</small><strong>${escapeHtml(String(item.ai_familiarity || '—'))}</strong></div></div>
  </article>`;
  document.getElementById('backToIndividualUsers').onclick = refreshDashboard;
}

async function downloadTrackingExport(exportName) {
  try {
    const response = await fetch(`${API_BASE_URL}/admin/exports/${encodeURIComponent(exportName)}.csv`, {
      headers: { Authorization: `Bearer ${state.authToken}` }
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `HTTP ${response.status}`);
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;

    const exportFilenames = {
      'multimodal-second-level':
        'multimodal_second_level.csv',
      'question-level-features':
        'question_level_features.csv'
    };

    link.download =
      exportFilenames[exportName] ||
      `cognitrack-${exportName}-tracking.csv`;

    link.click();
    URL.revokeObjectURL(url);
  } catch (error) {
    alert(`Tracking export failed: ${error.message}`);
  }
}

async function openDatasetValidationPage() {
  const container =
    document.getElementById(
      'dashboardContent'
    );

  if (
    !container ||
    !state.authToken
  ) {
    return;
  }

  clearInterval(
    dashboardTimer
  );

  container.innerHTML =
    '<article class="card panel">Validating final ML datasets…</article>';

  try {
    const response =
      await fetch(
        `${API_BASE_URL}/admin/validation`,
        {
          headers: {
            Authorization:
              `Bearer ${state.authToken}`
          }
        }
      );

    const data =
      await response
        .json()
        .catch(() => ({}));

    if (!response.ok) {
      throw new Error(
        data.detail ||
        `HTTP ${response.status}`
      );
    }

    const report =
      data.validation || {};

    const status =
      String(
        report.status || 'UNKNOWN'
      ).toUpperCase();

    const metric = (
      label,
      value
    ) => `
      <article class="card">
        <small>
          ${escapeHtml(label)}
        </small>
        <strong>
          ${escapeHtml(
            String(value ?? 0)
          )}
        </strong>
      </article>
    `;

    container.innerHTML = `
      <article class="card panel admin-detail-page">
        <div class="detail-page-heading">
          <div>
            <div class="section-label">
              FINAL DATASET VALIDATION
            </div>

            <h3>
              Validation Status:
              ${escapeHtml(status)}
            </h3>

            <p>
              PASS means no critical structural or feature-consistency
              errors were detected. Missing Camera or Behavior seconds
              are shown separately as availability warnings.
            </p>
          </div>

          <button
            class="secondary"
            id="backToAdminDashboard"
            type="button"
          >
            Back to dashboard
          </button>
        </div>

        <section class="monitor-summary admin-summary">
          ${metric(
            'Participants',
            report.participants
          )}
          ${metric(
            'Second-level rows',
            report.second_level_rows
          )}
          ${metric(
            'Question-level rows',
            report.question_level_rows
          )}
          ${metric(
            'Critical errors',
            report.critical_error_count
          )}
        </section>

        <div class="monitor-table admin-record-table">
          <table>
            <thead>
              <tr>
                <th>Validation check</th>
                <th>Count</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Duplicate second rows</td>
                <td>${Number(report.duplicate_second_rows || 0)}</td>
              </tr>
              <tr>
                <td>Duplicate question rows</td>
                <td>${Number(report.duplicate_question_rows || 0)}</td>
              </tr>
              <tr>
                <td>Missing participant IDs</td>
                <td>${Number(report.missing_participant_ids || 0)}</td>
              </tr>
              <tr>
                <td>Missing question IDs</td>
                <td>${Number(report.missing_question_ids || 0)}</td>
              </tr>
              <tr>
                <td>Invalid elapsed seconds</td>
                <td>${Number(report.invalid_elapsed_seconds || 0)}</td>
              </tr>
              <tr>
                <td>Invalid ratios</td>
                <td>${Number(report.invalid_ratios || 0)}</td>
              </tr>
              <tr>
                <td>Invalid emotion ratio sums</td>
                <td>${Number(report.invalid_emotion_ratio_sums || 0)}</td>
              </tr>
              <tr>
                <td>Negative feature values</td>
                <td>${Number(report.negative_feature_values || 0)}</td>
              </tr>
              <tr>
                <td>Invalid prompt rows</td>
                <td>${Number(report.invalid_prompt_rows || 0)}</td>
              </tr>
              <tr>
                <td>Camera-missing seconds</td>
                <td>${Number(report.camera_missing_seconds || 0)}</td>
              </tr>
              <tr>
                <td>Behavior-missing seconds</td>
                <td>${Number(report.behavior_missing_seconds || 0)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </article>
    `;

    document.getElementById(
      'backToAdminDashboard'
    ).onclick = () =>
      renderRoleDashboard('admin');

  } catch (error) {
    container.innerHTML = `
      <article class="card panel error">
        Dataset validation failed:
        ${escapeHtml(error.message)}
        <br><br>
        <button
          class="secondary"
          id="backToAdminDashboard"
          type="button"
        >
          Back to dashboard
        </button>
      </article>
    `;

    document.getElementById(
      'backToAdminDashboard'
    ).onclick = () =>
      renderRoleDashboard('admin');
  }
}


async function openAdminDataPage(dataset) {
  const container = document.getElementById('dashboardContent');
  if (!container || !state.authToken) return;
  clearInterval(dashboardTimer);
  container.innerHTML = '<article class="card panel">Loading administrator records…</article>';
  try {
    const response = await fetch(`${API_BASE_URL}/admin/data/${encodeURIComponent(dataset)}`, {
      headers: { Authorization: `Bearer ${state.authToken}` }
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    const records = data.records || [];
    container.innerHTML = `<article class="card panel admin-detail-page">
      <div class="detail-page-heading"><div><div class="section-label">ADMINISTRATOR DATA</div><h3>${escapeHtml(data.title || 'Details')}</h3><p>${records.length} record(s) shown. Each page loads its own protected dataset.</p></div><button class="secondary" id="backToAdminDashboard">Back to dashboard</button></div>
      ${renderAdminRecordTable(records, dataset)}
    </article>`;
    document.getElementById('backToAdminDashboard').onclick = () => renderRoleDashboard('admin');
  } catch (error) {
    container.innerHTML = `<article class="card panel error">Unable to load administrator data: ${escapeHtml(error.message)}<br><br><button class="secondary" id="backToAdminDashboard">Back to dashboard</button></article>`;
    document.getElementById('backToAdminDashboard').onclick = () => renderRoleDashboard('admin');
  }
}

function renderAdminRecordTable(records, dataset = '') {
  if (!records.length) return '<p>No records have been saved for this category yet.</p>';
  const columns = [...new Set(records.flatMap(record => Object.keys(record)))];
  const label = column => column.replaceAll('_', ' ');
  return `<div class="monitor-table admin-record-table"><table><thead><tr>${columns.map(column => `<th>${escapeHtml(label(column))}</th>`).join('')}</tr></thead><tbody>${records.map(record => `<tr>${columns.map(column => `<td>${escapeHtml(formatAdminValue(record[column]))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function formatAdminValue(value) {
  if (value === undefined || value === null || value === '') return '—';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function renderBarChart(values) {
  const entries = Object.entries(values);
  if (!entries.length) return '<p>No stored data yet.</p>';
  const maximum = Math.max(1, ...entries.map(([, value]) => Number(value)));
  return `<div class="bar-chart">${entries.map(([label,value]) => `<div class="bar-row"><span>${escapeHtml(label)}</span><div><i style="width:${Math.max(2, Number(value) / maximum * 100)}%"></i></div><strong>${Number(value)}</strong></div>`).join('')}</div>`;
}

function renderStoredResultRow(item) {
  const total = Math.max(0, Number(item.time_spent_seconds || 0));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = Math.floor(total % 60);
  const duration = `${hours ? `${String(hours).padStart(2,'0')}:` : ''}${String(minutes).padStart(2,'0')}:${String(seconds).padStart(2,'0')}`;
  return `<tr><td><strong>${escapeHtml(String(item.participant_id))}</strong></td><td>${escapeHtml(String(item.full_name || 'Unknown participant'))}</td><td><strong>${duration}</strong></td></tr>`;
}

function formatDuration(totalSeconds) {
  const durationSeconds = Math.max(0, Number(totalSeconds || 0));
  const hours = Math.floor(durationSeconds / 3600);
  const minutes = Math.floor((durationSeconds % 3600) / 60);
  const seconds = durationSeconds % 60;
  return `${hours ? `${String(hours).padStart(2,'0')}:` : ''}${String(minutes).padStart(2,'0')}:${String(seconds).padStart(2,'0')}`;
}

function renderHostParticipantRow(item) {
  return `<tr>
    <td><strong>${escapeHtml(String(item.participant_id))}</strong></td>
    <td><span class="monitor-state">${escapeHtml(String(item.status))}</span></td>
    <td>${Number(item.progress_percent || 0).toFixed(1)}%</td>
    <td><strong>${formatDuration(item.time_spent_seconds)}</strong></td>
  </tr>`;
}

async function restoreAuthenticatedRole() {
  const token = sessionStorage.getItem('cognitrack_auth_token') || '';
  const expectedRole = sessionStorage.getItem('cognitrack_auth_role') || '';
  if (!token || !expectedRole) return false;
  try {
    const response = await fetch(`${API_BASE_URL}/auth/me`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || result.role !== expectedRole) throw new Error('Invalid session');
    state.authToken = token;
    state.authRole = result.role;
    if (result.role === 'dashboard') {
      const savedMode = sessionStorage.getItem(DASHBOARD_MODE_STORAGE_KEY);
      if (savedMode === 'individual' || savedMode === 'group') renderIndependentDashboard(savedMode);
      else renderDashboardLoginChoices();
    } else {
      renderRoleDashboard(result.role);
    }
    return true;
  } catch (_error) {
    sessionStorage.removeItem('cognitrack_auth_token');
    sessionStorage.removeItem('cognitrack_auth_role');
    return false;
  }
}

async function loadLlmProviderStatus() {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, { cache: 'no-store' });
    const result = await response.json().catch(() => ({}));
    if (response.ok && result.llm_providers) state.llmProviders = result.llm_providers;
  } catch (_error) {
    // Keep all choices visible if health status cannot be loaded; the API will
    // still return a specific provider error when a request is attempted.
    state.llmProviders = null;
  }
}

restoreAuthenticatedRole().then(async restored => {
  if (restored) return;
  await loadLlmProviderStatus();
  if (restoreParticipantState()) {
    await resumeParticipantState();
  } else {
    renderLogin();
  }
});
