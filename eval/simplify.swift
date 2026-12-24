// stdin lines -> Traditional to Simplified Chinese (ICU, built into Apple platforms)
import Foundation
while let l = readLine() { print(l.applyingTransform(StringTransform("Hant-Hans"), reverse: false) ?? l) }
