import SwiftUI
import UIKit

/// 画面回転の許可範囲を明示する。
/// Info.plist の UISupportedInterfaceOrientations と二重に宣言することで、
/// SwiftUI の WindowGroup（UIHostingController）側でも
/// 縦・横両対応であることを保証する。
final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        supportedInterfaceOrientationsFor window: UIWindow?
    ) -> UIInterfaceOrientationMask {
        [.portrait, .landscapeLeft, .landscapeRight]
    }
}

@main
struct DeinterlacePlayerApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
