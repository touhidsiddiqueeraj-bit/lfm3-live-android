package com.lfm3.live

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.RenderEffect
import android.graphics.Shader
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.provider.OpenableColumns
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.TextureView
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {

    private lateinit var cfg: EngineConfig
    private val engine = NativeEngine()
    private val audio = AudioPipeline()
    private lateinit var cameraHelper: CameraHelper
    private val ui = Handler(Looper.getMainLooper())
    private val inferExec = Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching { Process.setThreadPriority(-10) }
            r.run()
        }, "aya-infer").apply { priority = Thread.MAX_PRIORITY }
    }

    private lateinit var bgAurora: GlassBackgroundView
    private lateinit var mainChrome: LinearLayout
    private lateinit var statusDot: View
    private lateinit var tvModelName: TextView
    private lateinit var tvKvBadge: TextView
    private lateinit var btnNewChat: ImageButton
    private lateinit var tvTelemetry: TextView
    private lateinit var liveOrb: LiveOrbView
    private lateinit var cameraCard: FrameLayout
    private lateinit var cameraPreview: TextureView
    private lateinit var tvVisionBadge: TextView
    private lateinit var btnCameraClose: ImageButton
    private lateinit var btnGallery: ImageButton
    private lateinit var btnSnapFrame: TextView
    private lateinit var btnFlipCamera: ImageButton
    private lateinit var tvAttachedChip: TextView
    private lateinit var tvStateLabel: TextView
    private lateinit var loadProgress: ProgressBar
    private lateinit var captionCard: LinearLayout
    private lateinit var tvThinkToggle: TextView
    private lateinit var tvThinkBody: TextView
    private lateinit var captionScroll: ScrollView
    private lateinit var tvCaption: TextView
    private lateinit var textComposer: LinearLayout
    private lateinit var etPrompt: EditText
    private lateinit var btnSend: ImageButton
    private lateinit var modeLive: TextView
    private lateinit var modeText: TextView
    private lateinit var modeThink: TextView
    private lateinit var btnMic: ImageButton
    private lateinit var btnCamera: ImageButton
    private lateinit var btnKeyboard: ImageButton

    private lateinit var setupCard: LinearLayout
    private lateinit var tvSetupTitle: TextView
    private lateinit var tvSetupSub: TextView
    private lateinit var btnOneTapDownload: TextView
    private lateinit var downloadProgress: ProgressBar
    private lateinit var tvDownloadStats: TextView
    private lateinit var btnSetupCancel: TextView
    private lateinit var btnSetupAdvanced: TextView

    private lateinit var sheetOverlay: FrameLayout
    private lateinit var tvHwInfo: TextView
    private lateinit var btnStoragePerm: TextView
    private lateinit var quickDownloadContainer: LinearLayout
    private lateinit var modelListContainer: LinearLayout
    private lateinit var tuningContainer: LinearLayout

    private var caps = ModelCaps()
    private var loadedCtx = 0
    private var loadedKv: KvQuant? = null
    private var loadedUseGpu = false
    private var loadedGpuLayers = 0
    private var loadedOffloadKqv = true
    private var loadedFlashAttn = true
    private var detectedGpu = ""
    private val liveLoopActive = AtomicBoolean(false)
    private val isGenerating = AtomicBoolean(false)
    private val voiceTurnOpen = AtomicBoolean(false)
    private val isLoading = AtomicBoolean(false)
    private val isDownloading = AtomicBoolean(false)
    private val downloadCancel = AtomicBoolean(false)
    private var downloadThread: Thread? = null
    private var activeDownloadBundle: ModelBundle = ModelDownloader.FAST_VOICE
    private var cameraOpen = false
    private var frameAttached = false

    private val replyBuf = StringBuilder()
    private val thinkBuf = StringBuilder()
    private var thinkExpanded = false
    private val rmsOut = FloatArray(1)

    // Pre-allocated small ring of pre-roll frames (~200ms) so VAD never clips the first syllable!
    private val preRollFrames = ArrayDeque<FloatArray>(6)
    private var speechCommitted = false

    private val REQ_AUDIO = 101
    private val REQ_PICK_GGUF = 102
    private val REQ_AUDIO_SOFT = 103
    private val REQ_CAMERA = 104
    private val REQ_PICK_IMAGE = 105

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.setDecorFitsSystemWindows(false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        cfg = EngineConfig.load(this)
        // Crash-guard: if a previous Vulkan compat mode crashed during init, reset it to Default automatically.
        var recoveredFromCompatCrash = false
        if (EngineConfig.isVkInitPending(this)) {
            EngineConfig.markVkInitPending(this, false)
            if (cfg.vkCompatMode != 0) {
                cfg.vkCompatMode = 0
                EngineConfig.commitVkCompatMode(this, 0)
                recoveredFromCompatCrash = true
            }
        }
        // Must be applied before any llama_backend_init() / Vulkan driver initialization call.
        runCatching { engine.setVulkanCompatMode(cfg.vkCompatMode) }
        cameraHelper = CameraHelper(this).apply {
            onError = { msg -> ui.post { toast(msg) } }
        }
        bindViews()
        applyEdgeToEdgeInsets()
        applyGlassBlur()
        wireControls()
        wireAudioCallbacks()

        engine.vadConfigure(cfg.vadSensitivity, cfg.vadHangoverMs)
        audio.setPrebufferMs(cfg.replyBufferMs)
        audio.setSpeakerMode(this, cfg.useSpeaker)

        // Crash-guard: if a previous GPU launch crashed/hung natively before finishing load,
        // automatically recover to CPU (KleidiAI) so the app never black-screen boot-loops.
        var recoveredFromGpuCrash = false
        if (EngineConfig.isGpuLoadPending(this)) {
            EngineConfig.markGpuLoadPending(this, false)
            if (cfg.useGpu) {
                cfg.useGpu = false
                cfg.nGpuLayers = 0
                cfg.save(this)
                recoveredFromGpuCrash = true
            }
        }
        if (recoveredFromCompatCrash) {
            ui.post { toast("Previous Vulkan compat mode crashed — reset to Default") }
        }

        val deviceName = Build.MODEL?.takeIf { it.isNotBlank() } ?: "Android Device"
        tvHwInfo.text = "$deviceName • Detecting CPU / GPU…"

        updateModeUI()
        updateBadges()
        refreshTelemetry(0f, 0f, 0f, 0, cfg.nCtx)
        buildTuningControls()
        refreshQuickDownloads()
        refreshModelList()

        // Render the first glassmorphic frame immediately before touching Vulkan or model loading!
        window.decorView.post {
            if (recoveredFromGpuCrash) {
                toast("Previous GPU launch didn't finish — switched to CPU")
            }

            // Probe CPU & Vulkan GPU strictly off the Main UI thread
            inferExec.execute {
                if (cfg.vkCompatMode != 0) {
                    EngineConfig.markVkInitPending(this@MainActivity, true)
                }
                val hw: String
                val gpu: String
                try {
                    hw = runCatching { engine.detectHardware() }.getOrDefault("arm64-v8a")
                    gpu = runCatching { engine.detectGpu() }.getOrDefault("")
                } finally {
                    if (cfg.vkCompatMode != 0) {
                        EngineConfig.markVkInitPending(this@MainActivity, false)
                    }
                }
                val rss = runCatching { engine.getRssMb() }.getOrDefault(0f)
                ui.post {
                    detectedGpu = gpu
                    tvHwInfo.text = "$deviceName • $hw"
                    updateBadges()
                    if (!isLoading.get() && !caps.loaded) {
                        refreshTelemetry(0f, 0f, rss, 0, cfg.nCtx)
                    }
                    if (sheetOverlay.visibility == View.VISIBLE) {
                        buildTuningControls()
                    }
                }
            }

            // Zero-setup startup: auto-load saved or discovered model, otherwise show single Download button!
            when {
                cfg.modelPath.isNotEmpty() && File(cfg.modelPath).exists() -> {
                    hideSetupCard()
                    loadModelAsync()
                }
                ModelDownloader.isInstalled(this, ModelDownloader.FAST_VOICE) -> {
                    val dir = ModelDownloader.modelsDir(this)
                    cfg.modelPath = File(dir, ModelDownloader.FAST_VOICE.backbone.fileName).absolutePath
                    cfg.mmprojPath = ModelDownloader.FAST_VOICE.mmproj?.let { File(dir, it.fileName).absolutePath } ?: ""
                    cfg.save(this)
                    hideSetupCard()
                    loadModelAsync()
                }
                else -> {
                    val discovered = ModelDiscovery.scan(this).firstOrNull()
                    if (discovered != null && discovered.hasVoicePack) {
                        cfg.modelPath = discovered.backbone.absolutePath
                        cfg.mmprojPath = discovered.mmproj?.absolutePath ?: ""
                        cfg.save(this)
                        hideSetupCard()
                        loadModelAsync()
                    } else {
                        showSetupPrompt(ModelDownloader.FAST_VOICE)
                    }
                }
            }
        }
    }

    private fun bindViews() {
        bgAurora = findViewById(R.id.bgAurora)
        mainChrome = findViewById(R.id.mainChrome)
        statusDot = findViewById(R.id.statusDot)
        tvModelName = findViewById(R.id.tvModelName)
        tvKvBadge = findViewById(R.id.tvKvBadge)
        btnNewChat = findViewById(R.id.btnNewChat)
        tvTelemetry = findViewById(R.id.tvTelemetry)
        liveOrb = findViewById(R.id.liveOrb)
        cameraCard = findViewById(R.id.cameraCard)
        cameraPreview = findViewById(R.id.cameraPreview)
        tvVisionBadge = findViewById(R.id.tvVisionBadge)
        btnCameraClose = findViewById(R.id.btnCameraClose)
        btnGallery = findViewById(R.id.btnGallery)
        btnSnapFrame = findViewById(R.id.btnSnapFrame)
        btnFlipCamera = findViewById(R.id.btnFlipCamera)
        tvAttachedChip = findViewById(R.id.tvAttachedChip)
        tvStateLabel = findViewById(R.id.tvStateLabel)
        setupCard = findViewById(R.id.setupCard)
        tvSetupTitle = findViewById(R.id.tvSetupTitle)
        tvSetupSub = findViewById(R.id.tvSetupSub)
        btnOneTapDownload = findViewById(R.id.btnOneTapDownload)
        downloadProgress = findViewById(R.id.downloadProgress)
        tvDownloadStats = findViewById(R.id.tvDownloadStats)
        btnSetupCancel = findViewById(R.id.btnSetupCancel)
        btnSetupAdvanced = findViewById(R.id.btnSetupAdvanced)
        loadProgress = findViewById(R.id.loadProgress)
        captionCard = findViewById(R.id.captionCard)
        tvThinkToggle = findViewById(R.id.tvThinkToggle)
        tvThinkBody = findViewById(R.id.tvThinkBody)
        captionScroll = findViewById(R.id.captionScroll)
        tvCaption = findViewById(R.id.tvCaption)
        textComposer = findViewById(R.id.textComposer)
        etPrompt = findViewById(R.id.etPrompt)
        btnSend = findViewById(R.id.btnSend)
        modeLive = findViewById(R.id.modeLive)
        modeText = findViewById(R.id.modeText)
        modeThink = findViewById(R.id.modeThink)
        btnMic = findViewById(R.id.btnMic)
        btnCamera = findViewById(R.id.btnCamera)
        btnKeyboard = findViewById(R.id.btnKeyboard)

        sheetOverlay = findViewById(R.id.sheetOverlay)
        tvHwInfo = findViewById(R.id.tvHwInfo)
        btnStoragePerm = findViewById(R.id.btnStoragePerm)
        quickDownloadContainer = findViewById(R.id.quickDownloadContainer)
        modelListContainer = findViewById(R.id.modelListContainer)
        tuningContainer = findViewById(R.id.tuningContainer)
    }

    private fun applyEdgeToEdgeInsets() {
        val basePadH = dp(20)
        mainChrome.setOnApplyWindowInsetsListener { v, insets ->
            val sys = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
            v.setPadding(basePadH, sys.top + dp(10), basePadH, sys.bottom + dp(14))
            insets
        }
        sheetOverlay.setOnApplyWindowInsetsListener { v, insets ->
            val sys = insets.getInsets(WindowInsets.Type.systemBars())
            v.setPadding(0, sys.top, 0, sys.bottom)
            insets
        }
    }

    private fun applyGlassBlur() {
        // Hardware-accelerated GPU blur on Android 12+ (minimal CPU/RAM overhead)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            bgAurora.setRenderEffect(RenderEffect.createBlurEffect(52f, 52f, Shader.TileMode.CLAMP))
        }
    }

    private fun wireControls() {
        findViewById<View>(R.id.modelPill).setOnClickListener { openSheet() }
        btnNewChat.setOnClickListener { startNewChat() }
        findViewById<View>(R.id.btnSettings).setOnClickListener { openSheet() }
        findViewById<View>(R.id.btnCloseSheet).setOnClickListener { closeSheet() }
        sheetOverlay.setOnClickListener { closeSheet() }
        findViewById<View>(R.id.sheetCard).setOnClickListener { /* consume */ }

        liveOrb.setOnClickListener { handlePrimaryOrbAction() }
        btnMic.setOnClickListener { handlePrimaryOrbAction() }

        btnCamera.setOnClickListener { toggleCameraPanel() }
        btnCameraClose.setOnClickListener { closeCameraPanel() }
        btnFlipCamera.setOnClickListener {
            cameraHelper.flipCamera()
            tvVisionBadge.text = if (cameraHelper.isFrontFacing()) "LIVE VISION • FRONT" else "LIVE VISION"
        }
        btnSnapFrame.setOnClickListener { captureCurrentCameraFrame(showToast = true) }
        btnGallery.setOnClickListener { openImagePicker() }
        tvAttachedChip.setOnClickListener { clearAttachedFrame() }

        btnOneTapDownload.setOnClickListener {
            if (!isDownloading.get()) {
                startBundleDownload(activeDownloadBundle)
            }
        }
        btnSetupCancel.setOnClickListener {
            downloadCancel.set(true)
        }
        btnSetupAdvanced.setOnClickListener {
            openSheet()
        }

        modeLive.setOnClickListener { selectMode(AppMode.LIVE_VOICE) }
        modeText.setOnClickListener { selectMode(AppMode.FAST_TEXT) }
        modeThink.setOnClickListener { selectMode(AppMode.DEEP_THINK) }

        btnKeyboard.setOnClickListener {
            val show = textComposer.visibility != View.VISIBLE
            textComposer.visibility = if (show) View.VISIBLE else View.GONE
            if (show) {
                etPrompt.requestFocus()
                getSystemService(InputMethodManager::class.java)?.showSoftInput(etPrompt, 0)
            } else {
                hideKeyboard()
            }
        }

        btnSend.setOnClickListener { submitTypedPrompt() }
        etPrompt.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                submitTypedPrompt()
                true
            } else false
        }

        tvThinkToggle.setOnClickListener {
            thinkExpanded = !thinkExpanded
            tvThinkBody.visibility = if (thinkExpanded) View.VISIBLE else View.GONE
            tvThinkToggle.text = if (thinkExpanded) "Thinking trace ▴" else "Thinking trace ▾"
        }

        findViewById<View>(R.id.btnScanModels).setOnClickListener {
            refreshModelList()
            toast("Storage scanned")
        }
        findViewById<View>(R.id.btnPickFile).setOnClickListener {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
            }
            startActivityForResult(intent, REQ_PICK_GGUF)
        }
        btnStoragePerm.setOnClickListener {
            val intent = Intent(
                Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
        }
        findViewById<View>(R.id.btnResetKv).setOnClickListener {
            stopLiveSession()
            inferExec.execute {
                engine.resetConversation()
                ui.post {
                    clearCaptions()
                    refreshTelemetry(0f, 0f, engine.getRssMb(), 0, cfg.nCtx)
                    toast("KV cache cleared")
                }
            }
        }
        findViewById<View>(R.id.btnApplyReload).setOnClickListener {
            cfg.save(this)
            closeSheet()
            loadModelAsync()
        }
        findViewById<View>(R.id.btnUnload).setOnClickListener {
            stopLiveSession()
            inferExec.execute {
                engine.unload()
                caps = ModelCaps()
                ui.post {
                    updateBadges()
                    setVisualState(GlassBackgroundView.VisualState.IDLE, "MODEL UNLOADED")
                    refreshTelemetry(0f, 0f, engine.getRssMb(), 0, cfg.nCtx)
                    toast("RAM freed")
                }
            }
        }
        findViewById<View>(R.id.btnDebugLog).setOnClickListener {
            showDebugLogDialog()
        }
    }

    private fun selectMode(mode: AppMode) {
        if (mode == AppMode.DEEP_THINK && caps.loaded && !caps.supportsThinking) {
            val reason = if (caps.isOmni) "LFM3-Omni is non-reasoning" else "Model lacks thinking mode"
            toast(reason)
            return
        }
        cfg.appMode = mode
        cfg.save(this)
        updateModeUI()
        if (mode != AppMode.LIVE_VOICE && liveLoopActive.get()) {
            stopLiveSession()
        }
        if (mode == AppMode.LIVE_VOICE) {
            textComposer.visibility = View.GONE
            hideKeyboard()
            toast("Live mode: Thinking OFF for real-time voice")
        } else if (mode == AppMode.DEEP_THINK) {
            textComposer.visibility = View.VISIBLE
            toast("Deep Think ON (text-only)")
        } else {
            textComposer.visibility = View.VISIBLE
            toast("Fast Text: Thinking OFF")
        }
    }

    private fun updateModeUI() {
        fun style(tv: TextView, active: Boolean) {
            tv.setBackgroundResource(if (active) R.drawable.glass_pill_active_bg else 0)
            tv.setTextColor(getColor(if (active) R.color.text_primary else R.color.text_secondary))
            tv.setTypeface(null, if (active) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        }
        style(modeLive, cfg.appMode == AppMode.LIVE_VOICE)
        style(modeText, cfg.appMode == AppMode.FAST_TEXT)
        style(modeThink, cfg.appMode == AppMode.DEEP_THINK)
    }

    private fun handlePrimaryOrbAction() {
        if (isLoading.get() || isDownloading.get()) return
        if (!caps.loaded) {
            if (setupCard.visibility == View.VISIBLE) {
                startBundleDownload(activeDownloadBundle)
            } else {
                openSheet()
            }
            return
        }
        // Barge-in / stop while speaking or generating
        if (isGenerating.get() || audio.isPlaybackActive()) {
            interruptGeneration()
            return
        }
        if (!caps.hasAudioIn) {
            toast("Load an audio mmproj for voice chat")
            openSheet()
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_AUDIO)
            return
        }

        if (liveLoopActive.get()) {
            if (!cfg.handsFreeVad && voiceTurnOpen.get()) {
                // Push-to-talk release -> commit!
                commitCurrentVoiceTurn()
            } else {
                stopLiveSession()
            }
        } else {
            // Force Live mode (thinking OFF) for real-time voice-to-voice!
            if (cfg.appMode == AppMode.DEEP_THINK) {
                cfg.appMode = AppMode.LIVE_VOICE
                cfg.save(this)
                updateModeUI()
            }
            startLiveSession()
        }
    }

    private fun startLiveSession() {
        engine.vadConfigure(cfg.vadSensitivity, cfg.vadHangoverMs)
        engine.vadReset()
        preRollFrames.clear()
        speechCommitted = false
        liveLoopActive.set(true)
        btnMic.setImageResource(R.drawable.ic_stop)
        audio.ensurePlayback(caps.audioOutRate)

        if (!audio.startCapture()) {
            liveLoopActive.set(false)
            btnMic.setImageResource(R.drawable.ic_mic)
            toast("Could not open microphone")
            return
        }

        if (cfg.handsFreeVad) {
            setVisualState(GlassBackgroundView.VisualState.LISTENING, "LISTENING")
        } else {
            // Push-to-talk starts capturing immediately
            openVoiceTurnAsync()
            setVisualState(GlassBackgroundView.VisualState.LISTENING, "SPEAK — TAP TO SEND")
        }
    }

    private fun stopLiveSession() {
        liveLoopActive.set(false)
        engine.cancel()
        audio.stopCapture()
        audio.flushPlayback()
        if (voiceTurnOpen.getAndSet(false)) {
            inferExec.execute { engine.abortVoiceInput() }
        }
        preRollFrames.clear()
        btnMic.setImageResource(R.drawable.ic_mic)
        setVisualState(
            GlassBackgroundView.VisualState.IDLE,
            if (caps.loaded) "TAP TO SPEAK" else "TAP TO SELECT MODEL"
        )
    }

    private fun interruptGeneration() {
        engine.cancel()
        audio.flushPlayback()
        isGenerating.set(false)
        if (liveLoopActive.get()) {
            engine.vadReset()
            speechCommitted = false
            setVisualState(GlassBackgroundView.VisualState.LISTENING, "LISTENING")
        } else {
            setVisualState(GlassBackgroundView.VisualState.IDLE, "TAP TO SPEAK")
        }
    }

    private fun wireAudioCallbacks() {
        audio.onPlaybackStarted = {
            ui.post {
                if (isGenerating.get() || audio.isPlaybackActive()) {
                    setVisualState(GlassBackgroundView.VisualState.SPEAKING, "SPEAKING")
                }
            }
        }
        audio.onOutputRms = { rms ->
            ui.post {
                liveOrb.setAudioLevel(rms)
                bgAurora.setEnergy(rms)
            }
        }
        audio.onPlaybackDrained = {
            ui.post {
                if (liveLoopActive.get() && !isGenerating.get()) {
                    engine.vadReset()
                    speechCommitted = false
                    setVisualState(GlassBackgroundView.VisualState.LISTENING, "LISTENING")
                } else if (!isGenerating.get()) {
                    setVisualState(
                        GlassBackgroundView.VisualState.IDLE,
                        if (caps.loaded) "TAP TO SPEAK" else "READY TO SETUP"
                    )
                }
            }
        }
        audio.onCaptureFrame = capture@{ f32, n ->
            if (!liveLoopActive.get()) return@capture
            val copy = f32.copyOf(n)

            if (!cfg.handsFreeVad) {
                // Push-to-talk mode: compute simple RMS for orb & stream directly
                var sum = 0.0
                for (i in 0 until n) sum += (copy[i] * copy[i]).toDouble()
                val rms = kotlin.math.sqrt(sum / n).toFloat()
                ui.post {
                    liveOrb.setAudioLevel(rms)
                    bgAurora.setEnergy(rms)
                }
                if (voiceTurnOpen.get()) {
                    inferExec.execute {
                        engine.pushVoicePcm(copy, n, AudioPipeline.CAPTURE_RATE)
                    }
                }
                return@capture
            }

            // Hands-free Gemini-Live VAD mode
            val vadState = engine.vadProcess(copy, n, AudioPipeline.CAPTURE_RATE, rmsOut)
            val rms = rmsOut[0]

            // Echo guard: ignore gentle speaker bleed while Aya is talking (tap orb or speak close to barge in)
            if (audio.isEchoGuardActive() && rms < 0.085f) {
                return@capture
            }

            if (!isGenerating.get() && !audio.isPlaybackActive()) {
                ui.post {
                    liveOrb.setAudioLevel(rms)
                    bgAurora.setEnergy(rms)
                }
            }

            when (vadState) {
                NativeEngine.VAD_SILENCE -> {
                    if (!voiceTurnOpen.get()) {
                        if (preRollFrames.size >= 5) preRollFrames.removeFirst()
                        preRollFrames.addLast(copy)
                    }
                }
                NativeEngine.VAD_START -> {
                    // Barge-in! If Aya is currently speaking/thinking, cancel immediately
                    if (isGenerating.get() || audio.isPlaybackActive()) {
                        ui.post { interruptGeneration() }
                    }
                    speechCommitted = false
                    val preRoll = preRollFrames.toList()
                    preRollFrames.clear()
                    openVoiceTurnAsync(preRoll, copy)
                    ui.post { setVisualState(GlassBackgroundView.VisualState.LISTENING, "LISTENING") }
                }
                NativeEngine.VAD_ONGOING -> {
                    if (voiceTurnOpen.get() && !speechCommitted) {
                        inferExec.execute {
                            engine.pushVoicePcm(copy, n, AudioPipeline.CAPTURE_RATE)
                        }
                    }
                }
                NativeEngine.VAD_END -> {
                    if (voiceTurnOpen.get() && !speechCommitted) {
                        speechCommitted = true
                        commitCurrentVoiceTurn()
                    }
                }
            }
        }
    }

    private fun openVoiceTurnAsync(preRoll: List<FloatArray> = emptyList(), first: FloatArray? = null) {
        if (!voiceTurnOpen.compareAndSet(false, true)) return
        // If user has live camera open while speaking, automatically attach the current frame!
        val liveImg = if (cameraOpen && !frameAttached && caps.hasVision) {
            cameraHelper.captureRgb24(512)
        } else null
        inferExec.execute {
            if (liveImg != null) {
                val imgErr = engine.setPendingImage(liveImg.rgb24, liveImg.width, liveImg.height)
                if (imgErr == null) {
                    ui.post { updateAttachedUI(true, "Frame sent") }
                }
            }
            val err = engine.beginVoiceTurn(cfg)
            if (err != null) {
                voiceTurnOpen.set(false)
                ui.post { toast(err) }
                return@execute
            }
            if (frameAttached || liveImg != null) {
                ui.post { updateAttachedUI(false) }
            }
            for (frame in preRoll) {
                engine.pushVoicePcm(frame, frame.size, AudioPipeline.CAPTURE_RATE)
            }
            if (first != null) {
                engine.pushVoicePcm(first, first.size, AudioPipeline.CAPTURE_RATE)
            }
        }
    }

    private fun commitCurrentVoiceTurn() {
        if (!voiceTurnOpen.getAndSet(false)) return
        isGenerating.set(true)
        audio.setPrebufferMs(cfg.replyBufferMs)
        audio.beginReply()
        ui.post {
            clearCaptions()
            setVisualState(GlassBackgroundView.VisualState.THINKING, "THINKING")
        }
        inferExec.execute {
            engine.commitVoiceTurn(cfg, makeStreamListener())
        }
    }

    private fun submitTypedPrompt() {
        val text = etPrompt.text.toString().trim()
        if (text.isEmpty()) return
        if (!caps.loaded) {
            openSheet()
            return
        }
        if (isGenerating.get()) {
            interruptGeneration()
        }
        val liveImg = if (cameraOpen && !frameAttached && caps.hasVision) {
            cameraHelper.captureRgb24(512)
        } else null
        etPrompt.setText("")
        hideKeyboard()
        clearCaptions()
        isGenerating.set(true)
        audio.setPrebufferMs(cfg.replyBufferMs)
        audio.beginReply()
        setVisualState(
            GlassBackgroundView.VisualState.THINKING,
            if (cfg.appMode == AppMode.DEEP_THINK) "REASONING" else "THINKING"
        )
        inferExec.execute {
            if (liveImg != null) {
                engine.setPendingImage(liveImg.rgb24, liveImg.width, liveImg.height)
            }
            ui.post { updateAttachedUI(false) }
            engine.runTextTurn(text, cfg, makeStreamListener())
        }
    }

    private fun makeStreamListener() = object : NativeEngine.StreamListener {
        override fun onText(utf8Bytes: ByteArray, isThinking: Boolean) {
            val chunk = String(utf8Bytes, Charsets.UTF_8)
            ui.post {
                if (isThinking) {
                    thinkBuf.append(chunk)
                    val shownThink = formatCaptionDisplay(thinkBuf.toString())
                    if (shownThink.isNotEmpty()) {
                        captionCard.visibility = View.VISIBLE
                        tvThinkToggle.visibility = View.VISIBLE
                        tvThinkBody.text = shownThink
                        if (!thinkExpanded) {
                            tvThinkToggle.text = "Thinking… ▾"
                        }
                        clampCaptionHeight()
                    }
                } else {
                    replyBuf.append(chunk)
                    val raw = replyBuf.toString()
                    val cleaned = formatCaptionDisplay(raw)
                    if (cleaned.isNotEmpty()) {
                        captionCard.visibility = View.VISIBLE
                        tvCaption.text = cleaned
                        if (thinkBuf.isNotEmpty() && !thinkExpanded) {
                            tvThinkToggle.text = "Thinking trace ▾"
                        }
                    } else if (raw.length >= 12) {
                        captionCard.visibility = View.VISIBLE
                        tvCaption.text = "[Blank tokens emitted — tap Stop and check Settings → Debug Log]"
                    }
                    if (captionCard.visibility == View.VISIBLE) {
                        clampCaptionHeight()
                        captionScroll.post { captionScroll.fullScroll(View.FOCUS_DOWN) }
                    }
                }
            }
        }

        override fun onAudio(pcm: FloatArray, sampleRate: Int) {
            // AudioPipeline prebuffers replyBufferMs (default 500 ms) before firing onPlaybackStarted
            audio.enqueueAudio(pcm, sampleRate)
        }

        override fun onStats(
            prefillTokS: Float, decodeTokS: Float, ttfaMs: Float,
            rssMb: Float, nPast: Int, nCtx: Int, nDecoded: Int
        ) {
            ui.post { refreshTelemetry(decodeTokS, ttfaMs, rssMb, nPast, nCtx) }
        }

        override fun onDone(cancelled: Boolean, errorUtf8: ByteArray) {
            isGenerating.set(false)
            // Flush any short reply (< prebufferMs) immediately instead of waiting forever
            audio.finishReply()
            val err = String(errorUtf8, Charsets.UTF_8)
            ui.post {
                if (err.isNotEmpty() && !cancelled) {
                    if (err.contains("NaN") || err.contains("Vulkan") || err.contains("Debug Log") || err.contains("corrupt")) {
                        val b = android.app.AlertDialog.Builder(this@MainActivity, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                            .setTitle("Generation error")
                            .setMessage(err)
                            .setPositiveButton("Find NaN Op") { _, _ -> runNanProbeDialog() }
                            .setNegativeButton("Debug Log") { _, _ -> showDebugLogDialog() }
                        if (caps.usingGpu && (loadedOffloadKqv && loadedFlashAttn)) {
                            b.setNeutralButton("Try F16 No-FA") { _, _ ->
                                cfg.useGpu = true
                                cfg.nGpuLayers = 99
                                cfg.offloadKqv = true
                                cfg.kvQuant = KvQuant.F16
                                cfg.flashAttn = false
                                cfg.save(this@MainActivity)
                                loadModelAsync()
                            }
                        } else {
                            b.setNeutralButton("Close", null)
                        }
                        b.show()
                    } else {
                        toast(err)
                    }
                }
                if (!audio.isPlaybackActive()) {
                    if (liveLoopActive.get()) {
                        engine.vadReset()
                        speechCommitted = false
                        setVisualState(GlassBackgroundView.VisualState.LISTENING, "LISTENING")
                    } else {
                        setVisualState(GlassBackgroundView.VisualState.IDLE, "TAP TO SPEAK")
                    }
                }
            }
        }
    }

    private fun loadModelAsync() {
        if (cfg.modelPath.isEmpty() || !File(cfg.modelPath).exists()) {
            showSetupPrompt(ModelDownloader.FAST_VOICE)
            return
        }
        if (isLoading.getAndSet(true)) return
        stopLiveSession()
        hideSetupCard()
        loadProgress.visibility = View.VISIBLE
        loadProgress.progress = 2
        val requestedCfg = cfg.copy()
        val loadingLabel = if (requestedCfg.useGpu && requestedCfg.nGpuLayers > 0) {
            "PREPARING AYA (GPU)"
        } else {
            "PREPARING AYA (CPU)"
        }
        setVisualState(GlassBackgroundView.VisualState.THINKING, loadingLabel)

        inferExec.execute {
            if (requestedCfg.useGpu && requestedCfg.nGpuLayers > 0) {
                EngineConfig.markGpuLoadPending(this@MainActivity, true)
            }
            val res = try {
                engine.load(requestedCfg, object : NativeEngine.ProgressListener {
                    override fun onProgress(progress: Float) {
                        ui.post { loadProgress.progress = (progress * 100).toInt().coerceIn(0, 100) }
                    }
                })
            } finally {
                if (requestedCfg.useGpu && requestedCfg.nGpuLayers > 0) {
                    EngineConfig.markGpuLoadPending(this@MainActivity, false)
                }
            }
            val newCaps = engine.getCaps()
            isLoading.set(false)
            ui.post {
                loadProgress.visibility = View.GONE
                caps = newCaps
                if (res.startsWith("ERR:")) {
                    val msg = res.removePrefix("ERR:")
                    setVisualState(GlassBackgroundView.VisualState.IDLE, "LOAD FAILED")
                    loadedCtx = 0
                    loadedKv = null
                    loadedUseGpu = false
                    loadedGpuLayers = 0
                    loadedOffloadKqv = true
                    loadedFlashAttn = true
                    updateBadges()
                    android.app.AlertDialog.Builder(this@MainActivity, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                        .setTitle("Could not apply settings")
                        .setMessage(msg)
                        .setPositiveButton("Use Safe CPU 8K + Q4_0") { _, _ ->
                            cfg.nCtx = 8192
                            cfg.kvQuant = KvQuant.Q4_0
                            cfg.flashAttn = true
                            cfg.nUbatch = 128
                            cfg.useGpu = false
                            cfg.nGpuLayers = 0
                            cfg.offloadKqv = false
                            cfg.save(this@MainActivity)
                            loadModelAsync()
                        }
                        .setNeutralButton("Debug Log") { _, _ -> showDebugLogDialog() }
                        .setNegativeButton("Close", null)
                        .show()
                } else {
                    if (res.startsWith("WARN:")) toast(res.removePrefix("WARN:"))
                    loadedCtx = caps.nCtx
                    loadedKv = requestedCfg.kvQuant
                    loadedUseGpu = caps.usingGpu
                    loadedGpuLayers = if (caps.usingGpu) requestedCfg.nGpuLayers else 0
                    loadedOffloadKqv = caps.usingGpu && requestedCfg.offloadKqv
                    loadedFlashAttn = if (requestedCfg.kvQuant != KvQuant.F16) true else requestedCfg.flashAttn
                    cfg.nCtx = caps.nCtx
                    cfg.save(this@MainActivity)
                    updateBadges()
                    refreshTelemetry(0f, 0f, engine.getRssMb(), 0, caps.nCtx)
                    // Default to Live Voice when audio mmproj is loaded, else Fast Text
                    if (caps.hasAudioIn && caps.hasAudioOut) {
                        cfg.appMode = AppMode.LIVE_VOICE
                    } else if (cfg.appMode == AppMode.LIVE_VOICE) {
                        cfg.appMode = AppMode.FAST_TEXT
                    }
                    updateModeUI()
                    setVisualState(
                        GlassBackgroundView.VisualState.IDLE,
                        if (caps.hasAudioIn && caps.hasAudioOut) "TAP TO SPEAK" else "TEXT READY"
                    )
                    if (caps.hasAudioIn && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                        requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_AUDIO_SOFT)
                    }
                }
            }
        }
    }

    private fun updateBadges() {
        if (caps.loaded) {
            tvModelName.text = "Aya"
            statusDot.background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(getColor(if (caps.hasAudioOut) R.color.accent_green else R.color.accent_cyan))
            }
        } else {
            tvModelName.text = "Aya"
            statusDot.background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(getColor(R.color.text_muted))
            }
        }
        val activeKv = loadedKv ?: cfg.kvQuant
        val activeCtx = if (loadedCtx > 0) loadedCtx else cfg.nCtx
        val activeGpu = if (caps.loaded) loadedUseGpu else (cfg.useGpu && cfg.nGpuLayers > 0 && detectedGpu.isNotEmpty())
        val wantGpu = cfg.useGpu && cfg.nGpuLayers > 0 && (caps.gpuAvailable || detectedGpu.isNotEmpty())
        val wantLayers = if (wantGpu) cfg.nGpuLayers else 0
        val wantOffloadKqv = wantGpu && cfg.offloadKqv
        val wantFa = if (cfg.kvQuant != KvQuant.F16) true else cfg.flashAttn
        val dirty = caps.loaded && (
            cfg.nCtx != loadedCtx ||
            cfg.kvQuant != loadedKv ||
            wantGpu != loadedUseGpu ||
            (wantGpu && wantLayers != loadedGpuLayers) ||
            (wantGpu && wantOffloadKqv != loadedOffloadKqv) ||
            wantFa != loadedFlashAttn
        )
        val backendTag = if (dirty) {
            if (wantGpu) "GPU" else "CPU"
        } else {
            if (activeGpu) "GPU" else "CPU"
        }
        tvKvBadge.text = if (dirty) {
            "$backendTag•${cfg.kvQuant.label}•${cfg.nCtx / 1024}K*"
        } else {
            "$backendTag•${activeKv.label}•${activeCtx / 1024}K"
        }
    }

    private fun refreshTelemetry(tokS: Float, ttfaMs: Float, rssMb: Float, nPast: Int, nCtx: Int) {
        val ttfa = if (ttfaMs > 0f) "${ttfaMs.toInt()}ms" else "--ms"
        val ctxStr = if (nCtx > 0) "$nPast/${nCtx / 1024}K" else "--"
        tvTelemetry.text = String.format("%.1f tok/s  •  %s  •  %.0fMB  •  %s", tokS, ttfa, rssMb, ctxStr)
    }

    private fun setVisualState(s: GlassBackgroundView.VisualState, label: String) {
        bgAurora.setVisualState(s)
        liveOrb.setState(s)
        tvStateLabel.text = label
    }

    private fun formatCaptionDisplay(raw: String): String {
        val trimmed = raw.trimStart('\n', '\r', ' ', '\t')
        if (trimmed.isEmpty()) return ""
        return trimmed.replace(Regex("\n{3,}"), "\n\n")
    }

    private fun clampCaptionHeight() {
        val availW = captionScroll.width - captionScroll.paddingLeft - captionScroll.paddingRight
        if (availW <= 0) {
            captionScroll.post { clampCaptionHeight() }
            return
        }
        val maxH = (resources.displayMetrics.heightPixels * 0.28f).toInt().coerceIn(dp(120), dp(240))
        tvCaption.measure(
            View.MeasureSpec.makeMeasureSpec(availW, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
        )
        val targetH = tvCaption.measuredHeight.coerceAtMost(maxH)
        val lp = captionScroll.layoutParams
        if (lp.height != targetH) {
            lp.height = targetH
            captionScroll.layoutParams = lp
        }
    }

    private fun runNanProbeDialog() {
        if (!caps.loaded) {
            toast("Load a model first")
            return
        }
        if (isGenerating.get()) {
            toast("Wait for current turn to stop")
            return
        }
        toast("Running per-op NaN probe…")
        val snap = cfg.copy()
        inferExec.execute {
            val report = runCatching { engine.probeNanOp(snap) }
                .getOrElse { "NaN probe failed: ${it.message}" }
            ui.post {
                val tv = TextView(this).apply {
                    text = report
                    setTextColor(0xFFE6EDF3.toInt())
                    typeface = android.graphics.Typeface.MONOSPACE
                    textSize = 11f
                    setTextIsSelectable(true)
                    setPadding(dp(14), dp(12), dp(14), dp(12))
                }
                val sv = ScrollView(this).apply {
                    setBackgroundColor(0xFF0D1117.toInt())
                    addView(tv)
                }
                android.app.AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                    .setTitle("First NaN Op Report")
                    .setView(sv)
                    .setPositiveButton("Copy") { _, _ ->
                        val cm = getSystemService(android.content.ClipboardManager::class.java)
                        cm?.setPrimaryClip(android.content.ClipData.newPlainText("Aya NaN Probe", report))
                        toast("Report copied")
                    }
                    .setNeutralButton("Debug Log") { _, _ -> showDebugLogDialog() }
                    .setNegativeButton("Close", null)
                    .show()
            }
        }
    }

    private fun showDebugLogDialog() {
        val compatLabel = EngineConfig.VK_COMPAT_LABELS.getOrElse(cfg.vkCompatMode) { "Default" }
        val header = buildString {
            appendLine("=== Aya v1.4.3 Debug Log ===")
            appendLine("Device: ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT})")
            appendLine("Config: gpu=${cfg.useGpu} layers=${cfg.nGpuLayers} kvGpu=${cfg.offloadKqv} fa=${cfg.flashAttn} compat=${cfg.vkCompatMode}($compatLabel) kv=${cfg.kvQuant.label} ctx=${cfg.nCtx} t=${cfg.nThreads}/${cfg.nThreadsBatch} mode=${cfg.appMode.label}")
            appendLine("Model: ${File(cfg.modelPath).name} | mmproj=${File(cfg.mmprojPath).name.ifEmpty { "none" }}")
            appendLine("Loaded: ${caps.loaded} usingGpu=${caps.usingGpu} gpuAvail=${caps.gpuAvailable} audioIn=${caps.hasAudioIn} audioOut=${caps.hasAudioOut} vis=${caps.hasVision} nCtx=${caps.nCtx}")
            appendLine("HW: ${tvHwInfo.text}")
            appendLine("--------------------------------")
        }
        val nativeLog = runCatching { engine.getDebugLog() }.getOrElse { "(failed to read native log: ${it.message})" }
        val fullText = header + nativeLog

        val tv = TextView(this).apply {
            text = fullText
            setTextColor(0xFFE6EDF3.toInt())
            typeface = android.graphics.Typeface.MONOSPACE
            textSize = 9.5f
            setTextIsSelectable(true)
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        val sv = ScrollView(this).apply {
            setBackgroundColor(0xFF0D1117.toInt())
            addView(tv)
            post { fullScroll(View.FOCUS_DOWN) }
        }
        android.app.AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle("Engine Debug Log")
            .setView(sv)
            .setPositiveButton("Copy") { _, _ ->
                val cm = getSystemService(android.content.ClipboardManager::class.java)
                cm?.setPrimaryClip(android.content.ClipData.newPlainText("Aya Debug Log", fullText))
                toast("Debug log copied")
            }
            .setNeutralButton("Find NaN Op") { _, _ -> runNanProbeDialog() }
            .setNegativeButton("Clear") { _, _ ->
                runCatching { engine.clearDebugLog() }
                toast("Debug log cleared")
            }
            .show()
    }

    private fun clearCaptions() {
        replyBuf.setLength(0)
        thinkBuf.setLength(0)
        thinkExpanded = false
        tvCaption.text = ""
        tvThinkBody.text = ""
        tvThinkBody.visibility = View.GONE
        tvThinkToggle.visibility = View.GONE
        val lp = captionScroll.layoutParams
        lp.height = LinearLayout.LayoutParams.WRAP_CONTENT
        captionScroll.layoutParams = lp
        captionCard.visibility = View.GONE
    }

    private fun showSetupPrompt(bundle: ModelBundle) {
        activeDownloadBundle = bundle
        setupCard.visibility = View.VISIBLE
        tvSetupTitle.text = "Download Aya?"
        tvSetupSub.text = "${bundle.title} • ${bundle.sizeLabel} • Offline voice AI"
        btnOneTapDownload.visibility = View.VISIBLE
        btnOneTapDownload.text = "Download"
        downloadProgress.visibility = View.GONE
        tvDownloadStats.visibility = View.GONE
        btnSetupCancel.visibility = View.GONE
        btnSetupAdvanced.visibility = View.VISIBLE
        setVisualState(GlassBackgroundView.VisualState.IDLE, "READY TO SETUP")
    }

    private fun hideSetupCard() {
        setupCard.visibility = View.GONE
    }

    private fun startBundleDownload(bundle: ModelBundle) {
        if (isDownloading.getAndSet(true)) return
        activeDownloadBundle = bundle
        downloadCancel.set(false)
        stopLiveSession()
        closeSheet()

        setupCard.visibility = View.VISIBLE
        tvSetupTitle.text = "Downloading ${bundle.title}"
        tvSetupSub.text = bundle.subtitle
        btnOneTapDownload.visibility = View.GONE
        btnSetupAdvanced.visibility = View.GONE
        downloadProgress.visibility = View.VISIBLE
        downloadProgress.progress = 0
        tvDownloadStats.visibility = View.VISIBLE
        tvDownloadStats.text = "Connecting to Hugging Face…"
        btnSetupCancel.visibility = View.VISIBLE
        setVisualState(GlassBackgroundView.VisualState.THINKING, "DOWNLOADING")

        downloadThread = Thread({
            ModelDownloader.download(this, bundle, downloadCancel, object : ModelDownloader.Listener {
                override fun onProgress(
                    downloadedBytes: Long,
                    totalBytes: Long,
                    speedBytesPerSec: Long,
                    fileLabel: String
                ) {
                    val permille = if (totalBytes > 0) ((downloadedBytes * 1000L) / totalBytes).toInt().coerceIn(0, 1000) else 0
                    val doneMb = downloadedBytes / 1_000_000.0
                    val totMb = totalBytes / 1_000_000.0
                    val speedMb = speedBytesPerSec / 1_000_000.0
                    val eta = if (speedBytesPerSec > 10_000) {
                        val sec = ((totalBytes - downloadedBytes).coerceAtLeast(0L) / speedBytesPerSec)
                        if (sec >= 60) "${sec / 60}m ${sec % 60}s left" else "${sec}s left"
                    } else ""
                    val line = if (speedMb > 0.05) {
                        String.format("%s • %.0f / %.0f MB • %.1f MB/s %s", fileLabel, doneMb, totMb, speedMb, eta)
                    } else {
                        String.format("%s • %.0f / %.0f MB", fileLabel, doneMb, totMb)
                    }
                    ui.post {
                        downloadProgress.progress = permille
                        tvDownloadStats.text = line
                    }
                }

                override fun onSuccess(backbonePath: String, mmprojPath: String) {
                    isDownloading.set(false)
                    cfg.modelPath = backbonePath
                    cfg.mmprojPath = mmprojPath
                    cfg.save(this@MainActivity)
                    ui.post {
                        hideSetupCard()
                        refreshQuickDownloads()
                        refreshModelList()
                        toast("Ready! Loading ${bundle.title}…")
                        loadModelAsync()
                    }
                }

                override fun onError(message: String, cancelled: Boolean) {
                    isDownloading.set(false)
                    ui.post {
                        downloadProgress.visibility = View.GONE
                        btnSetupCancel.visibility = View.GONE
                        btnOneTapDownload.visibility = View.VISIBLE
                        btnOneTapDownload.text = if (cancelled) "Resume Download" else "Retry Download"
                        btnSetupAdvanced.visibility = View.VISIBLE
                        tvSetupTitle.text = if (cancelled) "Download paused" else "Download interrupted"
                        tvDownloadStats.visibility = View.VISIBLE
                        tvDownloadStats.text = message
                        setVisualState(GlassBackgroundView.VisualState.IDLE, "PAUSED")
                    }
                }
            })
        }, "lfm3-hf-download").apply { start() }
    }

    private fun refreshQuickDownloads() {
        quickDownloadContainer.removeAllViews()
        for (b in ModelDownloader.ALL_BUNDLES) {
            val installed = ModelDownloader.isInstalled(this, b)
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundResource(if (installed) R.drawable.glass_pill_active_bg else R.drawable.glass_card_bg)
                setPadding(dp(14), dp(10), dp(12), dp(10))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dp(8) }
                isClickable = true
                isFocusable = true
                setOnClickListener {
                    if (installed) {
                        val dir = ModelDownloader.modelsDir(this@MainActivity)
                        cfg.modelPath = File(dir, b.backbone.fileName).absolutePath
                        cfg.mmprojPath = b.mmproj?.let { File(dir, it.fileName).absolutePath } ?: ""
                        cfg.save(this@MainActivity)
                        closeSheet()
                        loadModelAsync()
                    } else {
                        startBundleDownload(b)
                    }
                }
            }
            val info = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val title = TextView(this).apply {
                text = b.title
                setTextColor(getColor(R.color.text_primary))
                textSize = 13f
                setTypeface(null, android.graphics.Typeface.BOLD)
            }
            val sub = TextView(this).apply {
                text = "${b.subtitle} • ${b.sizeLabel}"
                setTextColor(getColor(R.color.text_secondary))
                textSize = 11f
            }
            val action = TextView(this).apply {
                text = if (installed) "Load" else "Get"
                setTextColor(getColor(if (installed) R.color.accent_green else R.color.accent_cyan))
                textSize = 12f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setBackgroundResource(R.drawable.glass_pill_bg)
                setPadding(dp(12), dp(6), dp(12), dp(6))
            }
            info.addView(title)
            info.addView(sub)
            card.addView(info)
            card.addView(action)
            quickDownloadContainer.addView(card)
        }
    }

    private fun openSheet() {
        btnStoragePerm.visibility = if (!Environment.isExternalStorageManager()) View.VISIBLE else View.GONE
        refreshQuickDownloads()
        refreshModelList()
        buildTuningControls()
        sheetOverlay.visibility = View.VISIBLE
    }

    private fun closeSheet() {
        sheetOverlay.visibility = View.GONE
    }

    private fun refreshModelList() {
        modelListContainer.removeAllViews()
        val found = ModelDiscovery.scan(this)
        if (found.isEmpty()) {
            val empty = TextView(this).apply {
                text = "No .gguf models found yet. Download from Hugging Face into /sdcard/Download or tap Import GGUF."
                setTextColor(getColor(R.color.text_secondary))
                textSize = 12f
                setPadding(dp(12), dp(10), dp(12), dp(10))
                setBackgroundResource(R.drawable.glass_card_bg)
            }
            modelListContainer.addView(empty)
            return
        }
        for (m in found) {
            val selected = m.backbone.absolutePath == cfg.modelPath
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundResource(if (selected) R.drawable.glass_pill_active_bg else R.drawable.glass_card_bg)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dp(8) }
                isClickable = true
                isFocusable = true
                setOnClickListener {
                    cfg.modelPath = m.backbone.absolutePath
                    cfg.mmprojPath = m.mmproj?.absolutePath ?: ""
                    cfg.save(this@MainActivity)
                    refreshModelList()
                    toast("Selected ${m.displayName}")
                }
            }
            val title = TextView(this).apply {
                text = m.displayName
                setTextColor(getColor(R.color.text_primary))
                textSize = 13f
                setTypeface(null, android.graphics.Typeface.BOLD)
            }
            val pairInfo = if (m.mmproj != null) {
                "${m.sizeMb} MB + ${m.mmproj.name} (${m.mmprojSizeMb} MB)"
            } else {
                "${m.sizeMb} MB • Text-only (no mmproj found)"
            }
            val sub = TextView(this).apply {
                text = pairInfo
                setTextColor(getColor(if (m.hasVoicePack) R.color.accent_teal else R.color.text_secondary))
                textSize = 11f
            }
            card.addView(title)
            card.addView(sub)
            modelListContainer.addView(card)
        }
    }

    private fun buildTuningControls() {
        tuningContainer.removeAllViews()

        fun addSection(label: String) {
            val tv = TextView(this).apply {
                text = label
                setTextColor(getColor(R.color.text_muted))
                textSize = 11f
                setTypeface(null, android.graphics.Typeface.BOLD)
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { topMargin = dp(12); bottomMargin = dp(6) }
            }
            tuningContainer.addView(tv)
        }

        fun addChipRow(items: List<Pair<String, Boolean>>, onPick: (Int) -> Unit) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            items.forEachIndexed { idx, (label, active) ->
                val chip = TextView(this).apply {
                    text = label
                    gravity = Gravity.CENTER
                    maxLines = 1
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                    setTextColor(getColor(if (active) R.color.text_primary else R.color.text_secondary))
                    setTypeface(null, if (active) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
                    setBackgroundResource(if (active) R.drawable.glass_pill_active_bg else R.drawable.glass_pill_bg)
                    setPadding(dp(5), dp(9), dp(5), dp(9))
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(6)
                    }
                    isClickable = true
                    isFocusable = true
                    setOnClickListener {
                        onPick(idx)
                        buildTuningControls()
                    }
                }
                row.addView(chip)
            }
            tuningContainer.addView(row)
        }

        // Universal performance presets
        addSection("PERFORMANCE PRESET")
        addChipRow(HardwarePreset.values().map { it.label to (cfg.presetId == it.id) }) { idx ->
            cfg.applyPreset(HardwarePreset.values()[idx])
            cfg.save(this)
            updateBadges()
        }

        // Compute Backend (Vulkan GPU with automatic CPU fallback)
        addSection("COMPUTE BACKEND")
        val hasGpu = caps.gpuAvailable || detectedGpu.isNotEmpty()
        addChipRow(listOf(
            "GPU (Vulkan)" to (cfg.useGpu && cfg.nGpuLayers > 0),
            "CPU (KleidiAI)" to (!cfg.useGpu || cfg.nGpuLayers <= 0)
        )) { idx ->
            if (idx == 0) {
                cfg.useGpu = true
                if (cfg.nGpuLayers <= 0) cfg.nGpuLayers = 99
            } else {
                cfg.useGpu = false
                cfg.nGpuLayers = 0
            }
            cfg.save(this)
            updateBadges()
        }
        if (cfg.useGpu && !hasGpu) {
            val gpuWarn = TextView(this).apply {
                text = "No Vulkan GPU detected on this device — will automatically run on CPU."
                setTextColor(getColor(R.color.text_muted))
                textSize = 11f
                setPadding(dp(4), dp(4), dp(4), dp(2))
            }
            tuningContainer.addView(gpuWarn)
        } else if (cfg.useGpu && cfg.nGpuLayers > 0) {
            addSection("GPU LAYERS OFFLOADED")
            val layerOpts = intArrayOf(99, 16, 8)
            addChipRow(listOf(
                "All (99)" to (cfg.nGpuLayers >= 24),
                "16 Layers" to (cfg.nGpuLayers == 16),
                "8 Layers" to (cfg.nGpuLayers == 8)
            )) { idx ->
                cfg.nGpuLayers = layerOpts[idx]
                cfg.save(this)
                updateBadges()
            }
            addSection("VULKAN ATTENTION & COMPATIBILITY")
            val effectiveFa = if (cfg.kvQuant != KvQuant.F16) true else cfg.flashAttn
            addChipRow(listOf(
                "KV on GPU: ${if (cfg.offloadKqv) "ON" else "OFF"}" to cfg.offloadKqv,
                "Flash Attn: ${if (effectiveFa) "ON" else "OFF"}" to effectiveFa
            )) { idx ->
                if (idx == 0) {
                    cfg.offloadKqv = !cfg.offloadKqv
                } else {
                    if (effectiveFa) {
                        cfg.flashAttn = false
                        if (cfg.kvQuant != KvQuant.F16) {
                            cfg.kvQuant = KvQuant.F16
                            toast("Switched KV to F16 (required for Flash Attn OFF)")
                        }
                    } else {
                        cfg.flashAttn = true
                    }
                }
                cfg.save(this)
                updateBadges()
            }
            addChipRow(EngineConfig.VK_COMPAT_LABELS.mapIndexed { i, lbl ->
                lbl to (cfg.vkCompatMode == i)
            }) { idx ->
                cfg.vkCompatMode = idx
                EngineConfig.commitVkCompatMode(this, idx)
                toast("Compat: ${EngineConfig.VK_COMPAT_LABELS[idx]} — close & reopen app to apply")
            }
            val vkHint = TextView(this).apply {
                text = "Compat modes take effect after restarting Aya (no longer disables F16). Use Debug Log → Find NaN Op to pinpoint the exact failing layer/op."
                setTextColor(getColor(R.color.text_muted))
                textSize = 10.5f
                setPadding(dp(4), dp(4), dp(4), dp(2))
            }
            tuningContainer.addView(vkHint)
        }

        // KV Cache Quantization (Q4_0 / Q8_0 require Flash Attn ON; F16 supports Flash Attn OFF)
        addSection("KV CACHE QUANTIZATION")
        addChipRow(KvQuant.values().map { "${it.label} (${it.hint})" to (cfg.kvQuant == it) }) { idx ->
            cfg.kvQuant = KvQuant.values()[idx]
            if (cfg.kvQuant != KvQuant.F16) cfg.flashAttn = true
            cfg.save(this)
            updateBadges()
        }

        // Context size
        addSection("CONTEXT WINDOW")
        addChipRow(EngineConfig.CONTEXT_SIZES.map { "${it / 1024}K" to (cfg.nCtx == it) }) { idx ->
            cfg.nCtx = EngineConfig.CONTEXT_SIZES[idx]
            cfg.save(this)
            updateBadges()
        }
        val wantGpuNow = cfg.useGpu && cfg.nGpuLayers > 0 && hasGpu
        val wantLayersNow = if (wantGpuNow) cfg.nGpuLayers else 0
        val wantKqvNow = wantGpuNow && cfg.offloadKqv
        val wantFaNow = if (cfg.kvQuant != KvQuant.F16) true else cfg.flashAttn
        if (caps.loaded && (
                cfg.nCtx != loadedCtx ||
                cfg.kvQuant != loadedKv ||
                wantGpuNow != loadedUseGpu ||
                (wantGpuNow && wantLayersNow != loadedGpuLayers) ||
                (wantGpuNow && wantKqvNow != loadedOffloadKqv) ||
                wantFaNow != loadedFlashAttn
            )) {
            val hint = TextView(this).apply {
                val b = if (wantGpuNow) "GPU" else "CPU"
                val kvLoc = if (wantGpuNow && !cfg.offloadKqv) " • CPU-KV" else ""
                val faTag = if (!wantFaNow) " • NoFA" else ""
                text = "Tap Apply & Load below to switch ($b$kvLoc$faTag • ${cfg.kvQuant.label} • ${cfg.nCtx / 1024}K)"
                setTextColor(getColor(R.color.accent_cyan))
                textSize = 11f
                setPadding(dp(4), dp(5), dp(4), dp(2))
            }
            tuningContainer.addView(hint)
        }

        // Threading
        addSection("DECODE THREADS (FAST CORES)")
        val tOptions = intArrayOf(2, 3, 4, 6, 8)
        addChipRow(tOptions.map { "${it}T" to (cfg.nThreads == it) }) { idx ->
            cfg.nThreads = tOptions[idx]
            cfg.nThreadsBatch = (cfg.nThreads + 2).coerceAtMost(8)
            cfg.save(this)
        }

        // Core pinning + mmap
        addSection("MEMORY & SCHEDULING")
        addChipRow(listOf(
            "Core Pin: ${if (cfg.pinCores) "ON" else "OFF"}" to cfg.pinCores,
            "mmap: ${if (cfg.useMmap) "ON" else "OFF"}" to cfg.useMmap
        )) { idx ->
            if (idx == 0) cfg.pinCores = !cfg.pinCores else cfg.useMmap = !cfg.useMmap
            cfg.save(this)
        }

        // Audio output routing (default Speaker like Gemini Live; Bluetooth/wired headsets auto-override)
        addSection("AUDIO OUTPUT")
        addChipRow(listOf(
            "Speaker" to cfg.useSpeaker,
            "Earpiece" to !cfg.useSpeaker
        )) { idx ->
            cfg.useSpeaker = (idx == 0)
            audio.setSpeakerMode(this, cfg.useSpeaker)
            cfg.save(this)
        }

        // Smooth voice playback buffer (prevents screeches/holes & adds natural thinking pause)
        addSection("REPLY BUFFER (SMOOTHER VOICE)")
        addChipRow(EngineConfig.REPLY_BUFFERS_MS.map { ms ->
            val lbl = if (ms == 1000) "1.0s" else "${ms}ms"
            lbl to (cfg.replyBufferMs == ms)
        }) { idx ->
            cfg.replyBufferMs = EngineConfig.REPLY_BUFFERS_MS[idx]
            audio.setPrebufferMs(cfg.replyBufferMs)
            cfg.save(this)
        }

        // Voice / VAD controls
        addSection("VOICE INTERACTION")
        addChipRow(listOf(
            "Hands-Free VAD" to cfg.handsFreeVad,
            "Push-to-Talk" to !cfg.handsFreeVad
        )) { idx ->
            cfg.handsFreeVad = (idx == 0)
            cfg.save(this)
        }

        addSection("VAD SILENCE HANGOVER")
        val vadTimes = intArrayOf(550, 750, 1100)
        addChipRow(listOf(
            "550ms Snappy" to (cfg.vadHangoverMs == 550),
            "750ms Balanced" to (cfg.vadHangoverMs == 750),
            "1.1s Relaxed" to (cfg.vadHangoverMs == 1100)
        )) { idx ->
            cfg.vadHangoverMs = vadTimes[idx]
            engine.vadConfigure(cfg.vadSensitivity, cfg.vadHangoverMs)
            cfg.save(this)
        }

        addSection("VOICE GENDER")
        addChipRow(listOf(
            "Female" to (cfg.voice == "female"),
            "Male" to (cfg.voice == "male")
        )) { idx ->
            cfg.voice = if (idx == 0) "female" else "male"
            cfg.save(this)
        }

        addSection("SYSTEM PROMPT")
        val etSys = EditText(this).apply {
            setText(cfg.systemPrompt)
            setTextColor(getColor(R.color.text_primary))
            setHintTextColor(getColor(R.color.text_muted))
            textSize = 12.5f
            setBackgroundResource(R.drawable.glass_card_bg)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            setOnFocusChangeListener { _, hasFocus ->
                if (!hasFocus) {
                    cfg.systemPrompt = text.toString().trim()
                    cfg.save(this@MainActivity)
                }
            }
        }
        tuningContainer.addView(etSys)
    }

    private fun startNewChat() {
        stopLiveSession()
        clearAttachedFrame()
        inferExec.execute {
            engine.resetConversation()
            ui.post {
                clearCaptions()
                refreshTelemetry(0f, 0f, engine.getRssMb(), 0, if (loadedCtx > 0) loadedCtx else cfg.nCtx)
                toast("New chat started")
            }
        }
    }

    private fun toggleCameraPanel() {
        if (cameraOpen) {
            closeCameraPanel()
            return
        }
        if (!caps.loaded || !caps.hasVision) {
            android.app.AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Vision requires Aya Omni")
                .setMessage("The current model does not include a vision encoder. Download or load Aya Omni (Voice + Vision) in Settings to show camera frames or photos.")
                .setPositiveButton("Open Models") { _, _ -> openSheet() }
                .setNegativeButton("Close", null)
                .show()
            return
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
            return
        }
        openCameraPanel()
    }

    private fun openCameraPanel() {
        cameraOpen = true
        liveOrb.visibility = View.INVISIBLE
        cameraCard.visibility = View.VISIBLE
        btnCamera.setBackgroundResource(R.drawable.glass_pill_active_bg)
        tvVisionBadge.text = if (frameAttached) "FRAME READY" else if (cameraHelper.isFrontFacing()) "LIVE VISION • FRONT" else "LIVE VISION"
        cameraHelper.start(cameraPreview)
    }

    private fun closeCameraPanel() {
        cameraOpen = false
        cameraHelper.stop()
        cameraCard.visibility = View.GONE
        liveOrb.visibility = View.VISIBLE
        btnCamera.setBackgroundResource(R.drawable.glass_pill_bg)
    }

    private fun captureCurrentCameraFrame(showToast: Boolean) {
        val img = cameraHelper.captureRgb24(512)
        if (img == null) {
            if (showToast) toast("Camera warming up — try again")
            return
        }
        inferExec.execute {
            val err = engine.setPendingImage(img.rgb24, img.width, img.height)
            ui.post {
                if (err != null) {
                    toast(err)
                } else {
                    updateAttachedUI(true, "Frame ready • Speak or type")
                    if (showToast) toast("Frame attached (${img.width}×${img.height})")
                }
            }
        }
    }

    private fun openImagePicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "image/*"
        }
        startActivityForResult(intent, REQ_PICK_IMAGE)
    }

    private fun handlePickedImage(uri: Uri) {
        toast("Preparing photo…")
        inferExec.execute {
            val img = runCatching { CameraHelper.decodeUriToRgb24(this, uri, 512) }.getOrNull()
            if (img == null) {
                ui.post { toast("Could not decode image") }
                return@execute
            }
            val err = engine.setPendingImage(img.rgb24, img.width, img.height)
            ui.post {
                if (err != null) {
                    toast(err)
                } else {
                    updateAttachedUI(true, "Photo ready • Speak or type")
                    toast("Photo attached (${img.width}×${img.height})")
                }
            }
        }
    }

    private fun clearAttachedFrame() {
        updateAttachedUI(false)
        inferExec.execute { engine.clearPendingImage() }
    }

    private fun updateAttachedUI(attached: Boolean, badgeText: String = "FRAME READY") {
        frameAttached = attached
        tvAttachedChip.visibility = if (attached && !cameraOpen) View.VISIBLE else View.GONE
        if (cameraOpen) {
            tvVisionBadge.text = if (attached) badgeText else if (cameraHelper.isFrontFacing()) "LIVE VISION • FRONT" else "LIVE VISION"
            btnSnapFrame.text = if (attached) "Retake Frame" else "Show Frame"
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_AUDIO && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            handlePrimaryOrbAction()
        } else if (requestCode == REQ_CAMERA && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            openCameraPanel()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        when (requestCode) {
            REQ_PICK_GGUF -> importGgufFromUri(uri)
            REQ_PICK_IMAGE -> handlePickedImage(uri)
        }
    }

    private fun importGgufFromUri(uri: Uri) {
        val fileName = queryDisplayName(uri) ?: "model.gguf"
        val destDir = getExternalFilesDir("models") ?: filesDir
        if (!destDir.exists()) destDir.mkdirs()
        val dest = File(destDir, fileName)
        toast("Copying $fileName…")
        inferExec.execute {
            runCatching {
                contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(dest).use { out -> input.copyTo(out, 256 * 1024) }
                }
            }.onSuccess {
                if (!fileName.lowercase().startsWith("mmproj")) {
                    cfg.modelPath = dest.absolutePath
                    cfg.mmprojPath = ModelDiscovery.findMmprojForPath(this, dest.absolutePath)
                } else {
                    cfg.mmprojPath = dest.absolutePath
                }
                cfg.save(this)
                ui.post {
                    refreshModelList()
                    toast("Imported $fileName")
                }
            }.onFailure { e ->
                ui.post { toast("Import failed: ${e.message}") }
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        return runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
    }

    private fun hideKeyboard() {
        currentFocus?.let {
            getSystemService(InputMethodManager::class.java)?.hideSoftInputFromWindow(it.windowToken, 0)
        }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    override fun onPause() {
        if (cameraOpen) {
            cameraHelper.stop()
        }
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        if (cameraOpen) {
            cameraHelper.start(cameraPreview)
        }
        if (sheetOverlay.visibility == View.VISIBLE) {
            btnStoragePerm.visibility = if (!Environment.isExternalStorageManager()) View.VISIBLE else View.GONE
            refreshModelList()
        }
    }

    override fun onDestroy() {
        downloadCancel.set(true)
        cameraHelper.stop()
        stopLiveSession()
        audio.release()
        inferExec.execute { engine.unload() }
        inferExec.shutdown()
        super.onDestroy()
    }
}
