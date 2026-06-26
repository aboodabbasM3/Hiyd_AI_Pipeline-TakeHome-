// ContentView.swift — Hiyd.AI
//
// ─────────────────────────────────────────────────────────────────────────────
// HEALTHKIT + BACKEND SETUP (already wired in this project)
//
//  • HealthKit capability is enabled (see Hiyd.AI.entitlements).
//  • NSHealthShareUsageDescription / NSHealthUpdateUsageDescription are set via
//    the target's INFOPLIST_KEY_* build settings.
//  • Info.plist adds an App Transport Security exception (NSAllowsLocalNetworking)
//    so the app can POST to the cleartext http://localhost:8000 dev backend.
//  • Run on a REAL device — HealthKit returns no data in the Simulator, and the
//    backend URL must be reachable from the device (use your Mac's LAN IP instead
//    of "localhost" when testing on hardware — see `Backend.analyzeURL`).
// ─────────────────────────────────────────────────────────────────────────────

import SwiftUI
import HealthKit
import UIKit
import UniformTypeIdentifiers

// MARK: - Backend configuration

enum Backend {
    /// The FastAPI `/analyze` endpoint. On a physical device "localhost" points at
    /// the phone itself, so swap in your Mac's LAN IP (e.g. http://192.168.1.20:8000).
    static let analyzeURL = URL(string: "http://192.168.4.83:8000/analyze")!

    /// The FastAPI `/chat` endpoint (same host as `analyzeURL`).
    static let chatURL = URL(string: "http://192.168.4.83:8000/chat")!
}

// MARK: - Outgoing JSON payload (exact schema required by the backend)

struct HealthReading: Encodable {
    let timestamp: String      // "YYYY-MM-DD HH:mm:ss"
    let heartRate: Int?        // BPM, null when no sample for the hour
    let steps: Int             // steps in the hour
    let motionContext: Int     // 0 = stationary, 2 = active
    let sleepStage: String?    // inBed | asleepCore | asleepDeep | asleepREM | awake | null
    let activeEnergy: Double   // kcal in the hour

    enum CodingKeys: String, CodingKey {
        case timestamp
        case heartRate     = "heart_rate"
        case steps
        case motionContext = "motion_context"
        case sleepStage    = "sleep_stage"
        case activeEnergy  = "active_energy"
    }

    // Encode optionals explicitly as `null` (the synthesized encoder would omit them).
    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(timestamp, forKey: .timestamp)
        try c.encode(heartRate, forKey: .heartRate)
        try c.encode(steps, forKey: .steps)
        try c.encode(motionContext, forKey: .motionContext)
        try c.encode(sleepStage, forKey: .sleepStage)
        try c.encode(activeEnergy, forKey: .activeEnergy)
    }
}

struct HealthPayload: Encodable {
    let readings: [HealthReading]
}

// MARK: - Incoming JSON response

struct PlanMetrics: Decodable {
    let fatigue: String?
    let overtrainingProbability: Double?
    let sleepLatencyMins: Double?

    enum CodingKeys: String, CodingKey {
        case fatigue
        case overtrainingProbability = "overtraining_probability"
        case sleepLatencyMins        = "sleep_latency_mins"
    }
}

struct PlanAction: Decodable {
    let action: String
    let targets: String
    let description: String
}

struct AnalysisResponse: Decodable {
    let primaryCauses: JSONValue?     // free-form object, rendered for display
    let baseline: PlanMetrics?
    let afterPlan: PlanMetrics?
    let openingMessage: String?
    let plan: [PlanAction]?

    enum CodingKeys: String, CodingKey {
        case primaryCauses  = "primary_causes"
        case baseline
        case afterPlan      = "after_plan"
        case openingMessage = "opening_message"
        case plan
    }
}

/// Minimal recursive JSON value so we can decode + display an arbitrarily-shaped
/// `primary_causes` object without knowing its schema ahead of time.
enum JSONValue: Decodable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: JSONValue])
    case array([JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            self = .null
        } else if let b = try? c.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? c.decode(Double.self) {
            self = .number(n)
        } else if let s = try? c.decode(String.self) {
            self = .string(s)
        } else if let o = try? c.decode([String: JSONValue].self) {
            self = .object(o)
        } else if let a = try? c.decode([JSONValue].self) {
            self = .array(a)
        } else {
            self = .null
        }
    }

    /// Flatten into "label: value" pairs for simple list display.
    func flattened(prefix: String = "") -> [(String, String)] {
        switch self {
        case .object(let dict):
            return dict.sorted { $0.key < $1.key }.flatMap { key, value -> [(String, String)] in
                let path = prefix.isEmpty ? key : "\(prefix).\(key)"
                return value.flattened(prefix: path)
            }
        case .array(let arr):
            return arr.enumerated().flatMap { idx, value in
                value.flattened(prefix: "\(prefix)[\(idx)]")
            }
        case .string(let s): return [(prefix, s)]
        case .number(let n):
            let isInt = n.rounded() == n
            return [(prefix, isInt ? String(Int(n)) : String(n))]
        case .bool(let b):   return [(prefix, b ? "true" : "false")]
        case .null:          return [(prefix, "—")]
        }
    }
}

// MARK: - HealthKit + networking manager

@MainActor
final class HealthKitManager: ObservableObject {

    private let store = HKHealthStore()

    @Published var status      = "Tap Sync to read HealthKit data and analyze it."
    @Published var isLoading   = false
    @Published var readingCount = 0
    @Published var lastSync: Date?
    @Published var result: AnalysisResponse?
    @Published var rawResponse: String?     // shown if the response can't be decoded
    @Published var errorMessage: String?

    // Exactly the four types requested.
    private let readTypes: Set<HKObjectType> = [
        HKObjectType.quantityType(forIdentifier: .heartRate)!,
        HKObjectType.quantityType(forIdentifier: .stepCount)!,
        HKObjectType.quantityType(forIdentifier: .activeEnergyBurned)!,
        HKObjectType.categoryType(forIdentifier: .sleepAnalysis)!,
    ]

    // MARK: Entry point

    func sync() {
        guard HKHealthStore.isHealthDataAvailable() else {
            status = "HealthKit is not available on this device."
            return
        }
        isLoading    = true
        errorMessage = nil
        result       = nil
        rawResponse  = nil
        status       = "Requesting HealthKit permission…"

        store.requestAuthorization(toShare: nil, read: readTypes) { [weak self] granted, error in
            guard let self else { return }
            Task { @MainActor in
                if let error {
                    self.fail("Authorization error: \(error.localizedDescription)")
                    return
                }
                guard granted else {
                    self.fail("HealthKit authorization was denied.")
                    return
                }
                await self.run()
            }
        }
    }

    private func run() async {
        do {
            status = "Reading the last 7 days of health data…"
            let readings = await buildReadings()
            self.readingCount = readings.count

            guard !readings.isEmpty else {
                fail("No HealthKit data found in the last 7 days. (HealthKit is empty in the Simulator.)")
                return
            }

            let payload = HealthPayload(readings: readings)
            let jsonData = try encodePayload(payload)
            logPayload(jsonData)

            status = "Uploading \(readings.count) readings to the backend…"
            let responseData = try await upload(jsonData)

            status = "Parsing analysis…"
            decodeResponse(responseData)

            self.lastSync  = Date()
            self.isLoading = false
            self.status    = "Analysis complete."
        } catch {
            fail("Failed: \(error.localizedDescription)")
        }
    }

    // MARK: File upload entry point

    /// Uploads a user-selected JSON file to `/analyze`, reusing the exact same
    /// multipart upload + decode path as the HealthKit flow. Navigation to the
    /// chat screen happens automatically once `result` becomes non-nil.
    func analyzeFile(_ pickResult: Result<Data, Error>) {
        switch pickResult {
        case .failure(let error):
            fail("Could not read the file: \(error.localizedDescription)")
        case .success(let fileData):
            isLoading    = true
            errorMessage = nil
            result       = nil
            rawResponse  = nil
            readingCount = 0
            status       = "Uploading file to the backend…"

            Task { @MainActor in
                do {
                    let responseData = try await upload(fileData)
                    status = "Parsing analysis…"
                    decodeResponse(responseData)
                    self.lastSync  = Date()
                    self.isLoading = false
                    self.status    = "Analysis complete."
                } catch {
                    fail("Failed: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: Build the 7-day, hourly readings

    private func buildReadings() async -> [HealthReading] {
        let now         = Date()
        let windowStart = Calendar.current.date(byAdding: .day, value: -7, to: now)!
        let predicate   = HKQuery.predicateForSamples(withStart: windowStart, end: now)

        async let hrRaw        = fetchQuantitySamples(.heartRate, predicate: predicate)
        async let stepBucket   = fetchHourlyStatistics(.stepCount, predicate: predicate,
                                                        anchor: windowStart, unit: .count())
        async let energyBucket = fetchHourlyStatistics(.activeEnergyBurned, predicate: predicate,
                                                        anchor: windowStart, unit: .kilocalorie())
        async let sleepRaw     = fetchCategorySamples(.sleepAnalysis, predicate: predicate)

        let (hr, steps, energy, sleep) = await (hrRaw, stepBucket, energyBucket, sleepRaw)

        return assembleHourly(windowStart: windowStart, windowEnd: now,
                              hrSamples: hr, stepStats: steps,
                              energyStats: energy, sleepSamples: sleep)
    }

    private func assembleHourly(
        windowStart: Date,
        windowEnd:   Date,
        hrSamples:   [HKQuantitySample],
        stepStats:   [Date: Double],
        energyStats: [Date: Double],
        sleepSamples: [HKCategorySample]
    ) -> [HealthReading] {

        let cal     = Calendar.current
        let bpmUnit = HKUnit(from: "count/min")
        let stamp   = DateFormatter()
        stamp.locale     = Locale(identifier: "en_US_POSIX")
        stamp.timeZone   = .current
        stamp.dateFormat = "yyyy-MM-dd HH:mm:ss"

        var hourCursor = cal.startOfHour(for: windowStart)
        var readings: [HealthReading] = []

        while hourCursor < windowEnd {
            let hourEnd = cal.date(byAdding: .hour, value: 1, to: hourCursor)!

            // Heart rate samples that started inside this hour.
            let hrInHour = hrSamples.filter { $0.startDate >= hourCursor && $0.startDate < hourEnd }
            let avgHR: Int? = hrInHour.isEmpty ? nil
                : Int(hrInHour.map { $0.quantity.doubleValue(for: bpmUnit) }.mean().rounded())

            // motion_context — derived from the HR samples' HeartRateMotionContext metadata.
            // 2 (active) if any sample in the hour is active, otherwise 0 (stationary).
            let isActive = hrInHour.contains { sample in
                (sample.metadata?[HKMetadataKeyHeartRateMotionContext] as? NSNumber)?.intValue
                    == HKHeartRateMotionContext.active.rawValue
            }
            let motionContext = isActive ? 2 : 0

            let steps  = Int((stepStats[hourCursor] ?? 0).rounded())
            let energy = (energyStats[hourCursor] ?? 0).rounded(to: 1)

            // sleep_stage — the sleep sample with the greatest overlap in this hour, or nil.
            let sleepStage = dominantSleepStage(in: sleepSamples, hourStart: hourCursor, hourEnd: hourEnd)

            // Emit hours that carry at least one observation.
            if avgHR != nil || steps > 0 || energy > 0 || sleepStage != nil {
                readings.append(HealthReading(
                    timestamp:     stamp.string(from: hourCursor),
                    heartRate:     avgHR,
                    steps:         steps,
                    motionContext: motionContext,
                    sleepStage:    sleepStage,
                    activeEnergy:  energy
                ))
            }
            hourCursor = hourEnd
        }
        return readings
    }

    /// Picks the sleep stage covering the most of [hourStart, hourEnd); nil for daytime.
    private func dominantSleepStage(in samples: [HKCategorySample],
                                    hourStart: Date, hourEnd: Date) -> String? {
        var overlapByStage: [Int: TimeInterval] = [:]
        for s in samples where s.startDate < hourEnd && s.endDate > hourStart {
            let overlap = min(s.endDate, hourEnd).timeIntervalSince(max(s.startDate, hourStart))
            overlapByStage[s.value, default: 0] += max(0, overlap)
        }
        guard let best = overlapByStage.max(by: { $0.value < $1.value })?.key else { return nil }
        return Self.sleepStageName(best)
    }

    private static func sleepStageName(_ value: Int) -> String? {
        switch HKCategoryValueSleepAnalysis(rawValue: value) {
        case .inBed:             return "inBed"
        case .awake:             return "awake"
        case .asleepCore:        return "asleepCore"
        case .asleepDeep:        return "asleepDeep"
        case .asleepREM:         return "asleepREM"
        case .asleepUnspecified: return "asleepCore"   // legacy "Asleep" → treat as core
        default:                 return nil
        }
    }

    // MARK: Encode + log

    private func encodePayload(_ payload: HealthPayload) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(payload)
    }

    private func logPayload(_ data: Data) {
        guard let json = String(data: data, encoding: .utf8) else { return }
        print("──── Hiyd.AI payload (\(readingCount) readings) ────")
        print(json)
    }

    // MARK: Multipart upload to /analyze

    private func upload(_ jsonData: Data) async throws -> Data {
        let boundary = "Boundary-\(UUID().uuidString)"
        var request  = URLRequest(url: Backend.analyzeURL)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)",
                         forHTTPHeaderField: "Content-Type")

        var body = Data()
        body.appendString("--\(boundary)\r\n")
        body.appendString("Content-Disposition: form-data; name=\"file\"; filename=\"health_data.json\"\r\n")
        body.appendString("Content-Type: application/json\r\n\r\n")
        body.append(jsonData)
        body.appendString("\r\n--\(boundary)--\r\n")
        request.httpBody = body

        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let snippet = String(data: data, encoding: .utf8) ?? ""
            throw NSError(domain: "Hiyd.AI", code: http.statusCode, userInfo: [
                NSLocalizedDescriptionKey: "Backend returned HTTP \(http.statusCode). \(snippet)"
            ])
        }
        return data
    }

    // MARK: Decode response

    private func decodeResponse(_ data: Data) {
        if let decoded = try? JSONDecoder().decode(AnalysisResponse.self, from: data) {
            self.result = decoded
            self.rawResponse = nil
        } else {
            // Couldn't match the expected shape — surface the raw text so nothing is lost.
            self.result = nil
            self.rawResponse = String(data: data, encoding: .utf8) ?? "Undecodable response."
        }
    }

    // MARK: HealthKit query wrappers

    private func fetchQuantitySamples(_ id: HKQuantityTypeIdentifier,
                                      predicate: NSPredicate) async -> [HKQuantitySample] {
        guard let type = HKObjectType.quantityType(forIdentifier: id) else { return [] }
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: true)
        return await withCheckedContinuation { cont in
            let q = HKSampleQuery(sampleType: type, predicate: predicate,
                                  limit: HKObjectQueryNoLimit, sortDescriptors: [sort]) { _, samples, _ in
                cont.resume(returning: (samples as? [HKQuantitySample]) ?? [])
            }
            store.execute(q)
        }
    }

    private func fetchCategorySamples(_ id: HKCategoryTypeIdentifier,
                                      predicate: NSPredicate) async -> [HKCategorySample] {
        guard let type = HKObjectType.categoryType(forIdentifier: id) else { return [] }
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: true)
        return await withCheckedContinuation { cont in
            let q = HKSampleQuery(sampleType: type, predicate: predicate,
                                  limit: HKObjectQueryNoLimit, sortDescriptors: [sort]) { _, samples, _ in
                cont.resume(returning: (samples as? [HKCategorySample]) ?? [])
            }
            store.execute(q)
        }
    }

    /// Returns [hourStart → cumulative sum] for the whole window.
    private func fetchHourlyStatistics(_ id: HKQuantityTypeIdentifier,
                                       predicate: NSPredicate,
                                       anchor: Date,
                                       unit: HKUnit) async -> [Date: Double] {
        guard let type = HKObjectType.quantityType(forIdentifier: id) else { return [:] }
        var hourInterval = DateComponents(); hourInterval.hour = 1
        let anchorDate = Calendar.current.startOfDay(for: anchor)

        return await withCheckedContinuation { cont in
            let q = HKStatisticsCollectionQuery(
                quantityType: type,
                quantitySamplePredicate: predicate,
                options: .cumulativeSum,
                anchorDate: anchorDate,
                intervalComponents: hourInterval
            )
            q.initialResultsHandler = { _, collection, _ in
                var result: [Date: Double] = [:]
                collection?.enumerateStatistics(from: anchorDate, to: Date()) { stats, _ in
                    if let sum = stats.sumQuantity() {
                        result[stats.startDate] = sum.doubleValue(for: unit)
                    }
                }
                cont.resume(returning: result)
            }
            store.execute(q)
        }
    }

    // MARK: Helpers

    private func fail(_ message: String) {
        errorMessage = message
        status       = message
        isLoading    = false
    }
}

// MARK: - Small extensions

private extension Array where Element == Double {
    func mean() -> Double { isEmpty ? 0 : reduce(0, +) / Double(count) }
}

private extension Double {
    func rounded(to places: Int) -> Double {
        let factor = pow(10.0, Double(places))
        return (self * factor).rounded() / factor
    }
}

private extension Calendar {
    func startOfHour(for date: Date) -> Date {
        var c = dateComponents([.year, .month, .day, .hour], from: date)
        c.minute = 0; c.second = 0; c.nanosecond = 0
        return self.date(from: c) ?? date
    }
}

private extension Data {
    mutating func appendString(_ string: String) {
        if let data = string.data(using: .utf8) { append(data) }
    }
}

// MARK: - JSON file picker

/// Wraps `UIDocumentPickerViewController` so the user can pick a `.json` file.
/// On selection the file is read as `Data` and handed back via `onPick`.
struct JSONDocumentPicker: UIViewControllerRepresentable {
    let onPick: (Result<Data, Error>) -> Void
    let onCancel: () -> Void

    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.json],
                                                    asCopy: true)
        picker.allowsMultipleSelection = false
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: UIDocumentPickerViewController,
                               context: Context) {}

    func makeCoordinator() -> Coordinator {
        Coordinator(onPick: onPick, onCancel: onCancel)
    }

    final class Coordinator: NSObject, UIDocumentPickerDelegate {
        let onPick: (Result<Data, Error>) -> Void
        let onCancel: () -> Void

        init(onPick: @escaping (Result<Data, Error>) -> Void,
             onCancel: @escaping () -> Void) {
            self.onPick = onPick
            self.onCancel = onCancel
        }

        func documentPicker(_ controller: UIDocumentPickerViewController,
                            didPickDocumentsAt urls: [URL]) {
            guard let url = urls.first else { onCancel(); return }
            let didAccess = url.startAccessingSecurityScopedResource()
            defer { if didAccess { url.stopAccessingSecurityScopedResource() } }
            do {
                let data = try Data(contentsOf: url)
                onPick(.success(data))
            } catch {
                onPick(.failure(error))
            }
        }

        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
            onCancel()
        }
    }
}

// MARK: - View

struct ContentView: View {

    @StateObject private var manager = HealthKitManager()
    @State private var showChat = false
    @State private var showFilePicker = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 24) {

                    Image(systemName: "heart.text.square.fill")
                        .font(.system(size: 64))
                        .foregroundStyle(.red)
                        .symbolEffect(.pulse, isActive: manager.isLoading)
                        .padding(.top, 12)

                    Text("Health Data Sync")
                        .font(.title2.weight(.semibold))

                    statusCard

                    // A decoded analysis pushes the chat screen (see onChange below).
                    // Only the undecodable-response fallback is shown inline.
                    if let raw = manager.rawResponse {
                        rawResponseView(raw)
                    }

                    syncButton

                    Text("or")
                        .font(.subheadline)
                        .foregroundStyle(.gray)

                    uploadButton

                    Text("Reads the last 7 days and POSTs them to \(Backend.analyzeURL.absoluteString).")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                        .padding(.bottom, 24)
                }
                .padding(.horizontal)
            }
            .navigationTitle("Hiyd.AI")
            .navigationDestination(isPresented: $showChat) {
                if let result = manager.result {
                    ChatView(analysis: result)
                }
            }
            .onChange(of: manager.result == nil) { _, isNil in
                // result transitioned from nil → decoded analysis: open the chat.
                if !isNil { showChat = true }
            }
            .sheet(isPresented: $showFilePicker) {
                JSONDocumentPicker(
                    onPick: { result in
                        showFilePicker = false
                        manager.analyzeFile(result)
                    },
                    onCancel: { showFilePicker = false }
                )
            }
        }
    }

    // MARK: Subviews

    private var statusCard: some View {
        VStack(spacing: 10) {
            Text(manager.status)
                .font(.body)
                .multilineTextAlignment(.center)
                .foregroundStyle(manager.errorMessage == nil ? Color.secondary : Color.red)

            if manager.readingCount > 0 {
                Label("\(manager.readingCount) hourly readings", systemImage: "waveform.path.ecg")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.green)
            }
            if let date = manager.lastSync {
                Text("Last sync: \(date.formatted(.dateTime.hour().minute().second()))")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
    }

    private func rawResponseView(_ raw: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Raw response")
                .font(.headline)
            Text(raw)
                .font(.caption.monospaced())
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var syncButton: some View {
        Button {
            manager.sync()
        } label: {
            HStack {
                if manager.isLoading {
                    ProgressView().tint(.white).padding(.trailing, 4)
                } else {
                    Image(systemName: "arrow.triangle.2.circlepath")
                }
                Text(manager.isLoading ? "Working…" : "Sync & Analyze")
                    .font(.headline)
            }
            .frame(maxWidth: .infinity)
            .padding()
        }
        .buttonStyle(.borderedProminent)
        .tint(.red)
        .disabled(manager.isLoading)
    }

    private var uploadButton: some View {
        Button {
            showFilePicker = true
        } label: {
            HStack {
                Image(systemName: "doc.badge.arrow.up")
                Text("Upload JSON File")
                    .font(.headline)
            }
            .frame(maxWidth: .infinity)
            .padding()
        }
        .buttonStyle(.borderedProminent)
        .tint(.blue)
        .disabled(manager.isLoading)
    }
}

// MARK: - Chat

/// A single message in the conversation.
struct ChatMessage: Identifiable {
    enum Role { case assistant, user }
    let id = UUID()
    let role: Role
    let text: String
}

/// `/chat` response body — we only need the reply.
private struct ChatReply: Decodable {
    let reply: String
}

@MainActor
final class ChatViewModel: ObservableObject {

    @Published var messages: [ChatMessage] = []
    @Published var draft = ""
    @Published var isSending = false
    @Published var errorMessage: String?

    let plan: [PlanAction]
    private let sessionID = "user_session_1"

    init(analysis: AnalysisResponse) {
        plan = analysis.plan ?? []
        if let opening = analysis.openingMessage, !opening.isEmpty {
            messages.append(ChatMessage(role: .assistant, text: opening))
        }
    }

    var canSend: Bool {
        !isSending && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    func send() async {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }

        messages.append(ChatMessage(role: .user, text: text))
        draft = ""
        isSending = true
        errorMessage = nil

        do {
            let reply = try await postChat(message: text)
            messages.append(ChatMessage(role: .assistant, text: reply))
        } catch {
            errorMessage = error.localizedDescription
        }
        isSending = false
    }

    private func postChat(message: String) async throws -> String {
        var request = URLRequest(url: Backend.chatURL)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(
            withJSONObject: ["session_id": sessionID, "message": message]
        )

        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let snippet = String(data: data, encoding: .utf8) ?? ""
            throw NSError(domain: "Hiyd.AI", code: http.statusCode, userInfo: [
                NSLocalizedDescriptionKey: "Chat backend returned HTTP \(http.statusCode). \(snippet)"
            ])
        }
        return try JSONDecoder().decode(ChatReply.self, from: data).reply
    }
}

struct ChatView: View {

    @StateObject private var vm: ChatViewModel
    @FocusState private var inputFocused: Bool

    init(analysis: AnalysisResponse) {
        _vm = StateObject(wrappedValue: ChatViewModel(analysis: analysis))
    }

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(Array(vm.messages.enumerated()), id: \.element.id) { index, message in
                            bubble(message)

                            // The plan list sits right under the opening message.
                            if index == 0, message.role == .assistant, !vm.plan.isEmpty {
                                planList
                            }
                        }

                        if vm.isSending {
                            HStack(spacing: 8) {
                                ProgressView()
                                Text("Thinking…").foregroundStyle(.secondary)
                            }
                            .font(.footnote)
                            .padding(.vertical, 4)
                        }

                        if let error = vm.errorMessage {
                            Text(error)
                                .font(.footnote)
                                .foregroundStyle(.red)
                        }

                        Color.clear.frame(height: 1).id(bottomAnchor)
                    }
                    .padding()
                }
                .onChange(of: vm.messages.count) { _, _ in
                    withAnimation { proxy.scrollTo(bottomAnchor, anchor: .bottom) }
                }
                .onChange(of: vm.isSending) { _, _ in
                    withAnimation { proxy.scrollTo(bottomAnchor, anchor: .bottom) }
                }
            }

            inputBar
        }
        .navigationTitle("Coach")
        .navigationBarTitleDisplayMode(.inline)
    }

    private let bottomAnchor = "chat-bottom"

    // MARK: Subviews

    private func bubble(_ message: ChatMessage) -> some View {
        HStack {
            if message.role == .user { Spacer(minLength: 48) }

            Text(message.text)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(message.role == .user ? Color.blue : Color(.systemGray5))
                .foregroundStyle(message.role == .user ? Color.white : Color.primary)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                .frame(maxWidth: .infinity,
                       alignment: message.role == .user ? .trailing : .leading)

            if message.role == .assistant { Spacer(minLength: 48) }
        }
    }

    private var planList: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Your Plan")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)

            ForEach(Array(vm.plan.enumerated()), id: \.offset) { _, action in
                VStack(alignment: .leading, spacing: 2) {
                    Text(action.action)
                        .font(.callout.weight(.semibold))
                    Text(action.targets)
                        .font(.caption)
                        .foregroundStyle(.blue)
                    Text(action.description)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var inputBar: some View {
        HStack(spacing: 10) {
            TextField("Message", text: $vm.draft, axis: .vertical)
                .textFieldStyle(.plain)
                .lineLimit(1...4)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(.systemGray6), in: Capsule())
                .focused($inputFocused)
                .onSubmit(send)

            Button(action: send) {
                Image(systemName: "arrow.up.circle.fill")
                    .font(.system(size: 30))
                    .foregroundStyle(vm.canSend ? Color.blue : Color.gray)
            }
            .disabled(!vm.canSend)
        }
        .padding(.horizontal)
        .padding(.vertical, 8)
        .background(.bar)
    }

    private func send() {
        guard vm.canSend else { return }
        Task { await vm.send() }
    }
}

#Preview {
    ContentView()
}

#Preview("Chat") {
    NavigationStack {
        ChatView(analysis: AnalysisResponse(
            primaryCauses: nil,
            baseline: nil,
            afterPlan: nil,
            openingMessage: "Hi! I reviewed your last 7 days. Your sleep latency is high — let's work on that.",
            plan: [
                PlanAction(action: "Wind-down routine",
                           targets: "Sleep latency",
                           description: "Dim lights and stop screens 45 min before bed."),
                PlanAction(action: "Zone-2 cardio",
                           targets: "Overtraining risk",
                           description: "Keep 3 sessions easy this week.")
            ]
        ))
    }
}
