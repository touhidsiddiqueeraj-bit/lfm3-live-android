-keep class com.lfm3.live.NativeEngine { *; }
-keep class com.lfm3.live.NativeEngine$* { *; }
-keepclasseswithmembers class * {
    native <methods>;
}
