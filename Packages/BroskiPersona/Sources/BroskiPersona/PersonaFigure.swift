import Foundation

/// The body Broski wears. Both share the head. `scripts/make-body.py` makes Adam's mesh and
/// Eve as the same mesh reshaped (same vertices, same order), so switching morphs between them.
public enum PersonaFigure: String, CaseIterable, Identifiable, Sendable {
    case adam
    case eve

    public var id: Self { self }

    public var title: String {
        switch self {
        case .adam: "Adam"
        case .eve: "Eve"
        }
    }

    /// The USDZ in the package resources.
    var resource: String { title }

    /// Where this figure sits on the Adam (0) to Eve (1) morph.
    var morph: Double { self == .eve ? 1 : 0 }

    /// Shared vertical stage span (Adam's 9.36 height plus headroom for turns and toe perspective).
    /// Keeping one stage scale across the morph lets Adam (6'0.5") and Eve (5'6.5") stand on the
    /// same floor at their true relative heights instead of zooming in to hide the difference.
    static let stageSpan: Double = 9.60

    /// Adam stands eight heads tall in full-body framing. His height sets the shared floor.
    static let adamHeight = 9.36
    private static let floorOffset = adamHeight / 2

    /// Sole depth below the head origin, in model units, at any point of the morph.
    static func sole(morph: Double) -> Double { adam.sole + (eve.sole - adam.sole) * morph }

    /// Vertical offset of the head origin above the stage midpoint, in model units, at any point
    /// of the morph. Anchors every figure's soles to the same floor line.
    static func center(morph: Double) -> Double { sole(morph: morph) - floorOffset }

    /// Portrait head scale relative to Adam at any point of the morph.
    static func headScale(morph: Double) -> Double { adam.headScale + (eve.headScale - adam.headScale) * morph }

    /// Sole depth below the head origin, in model units.
    var sole: Double {
        switch self {
        case .adam: Self.adamHeight - 0.62
        case .eve: 8.01     // crown +0.60, sole -8.01 -> 8.61 units (~5'6.5" / 169 cm, 92% height)
        }
    }

    /// Cranial scale relative to Adam (1.0).
    var headScale: Double {
        switch self {
        case .adam: 1.00
        case .eve: 0.98
        }
    }
}
