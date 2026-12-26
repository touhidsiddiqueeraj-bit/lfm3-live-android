package com.lfm3.live

import android.content.Context
import android.os.Environment
import java.io.File

data class DiscoveredModel(
    val backbone: File,
    val mmproj: File?,
    val sizeMb: Long,
    val mmprojSizeMb: Long
) {
    val displayName: String
        get() = backbone.name.removeSuffix(".gguf")

    val hasVoicePack: Boolean
        get() = mmproj != null
}

object ModelDiscovery {

    fun scanDirectories(ctx: Context): List<File> {
        val dirs = mutableListOf<File>()
        ctx.getExternalFilesDir("models")?.let {
            if (!it.exists()) it.mkdirs()
            dirs.add(it)
        }
        val sd = Environment.getExternalStorageDirectory()
        dirs.add(File(sd, "Download"))
        dirs.add(File(sd, "Downloads"))
        dirs.add(File(sd, "Models"))
        dirs.add(File(sd, "LFM3"))
        dirs.add(File(sd, "Documents"))
        return dirs.distinctBy { it.absolutePath }
    }

    fun scan(ctx: Context): List<DiscoveredModel> {
        val allGguf = mutableListOf<File>()
        for (dir in scanDirectories(ctx)) {
            if (!dir.exists() || !dir.isDirectory) continue
            collectGguf(dir, 0, allGguf)
        }

        val unique = allGguf.distinctBy { it.absolutePath }
        val mmprojs = unique.filter { isMmproj(it.name) }
        val backbones = unique.filter { !isMmproj(it.name) }

        return backbones
            .sortedWith(compareByDescending<File> { it.name.contains("lfm3", ignoreCase = true) }
                .thenBy { it.name.lowercase() })
            .map { bb ->
                val pair = findBestMmproj(bb, mmprojs)
                DiscoveredModel(
                    backbone = bb,
                    mmproj = pair,
                    sizeMb = bb.length() / (1024 * 1024),
                    mmprojSizeMb = (pair?.length() ?: 0L) / (1024 * 1024)
                )
            }
    }

    fun findBestMmproj(backbone: File, candidates: List<File>): File? {
        if (candidates.isEmpty()) return null
        val bName = backbone.name.lowercase()
        val sameDir = candidates.filter { it.parentFile?.absolutePath == backbone.parentFile?.absolutePath }
        val pool = if (sameDir.isNotEmpty()) sameDir else candidates

        // Identify family match (audio / omni / vl)
        val family = when {
            "audio" in bName -> "audio"
            "omni" in bName -> "omni"
            "vl" in bName -> "vl"
            else -> ""
        }
        val familyMatches = if (family.isNotEmpty()) {
            pool.filter { family in it.name.lowercase() }
        } else emptyList()
        if (family.isNotEmpty() && familyMatches.isEmpty()) return null

        val narrowed = if (familyMatches.isNotEmpty()) familyMatches else pool

        // Prefer matching quant, then Q8_0 (recommended by Liquid AI for 4-bit backbones), then Q4_K_M / Q4_0
        val quants = listOf("q4_k_m", "q4_0", "q8_0", "f16", "bf16")
        val myQuant = quants.firstOrNull { it in bName }
        if (myQuant != null) {
            narrowed.firstOrNull { myQuant in it.name.lowercase() }?.let { return it }
        }
        for (preferred in listOf("q8_0", "q4_k_m", "q4_0", "f16")) {
            narrowed.firstOrNull { preferred in it.name.lowercase() }?.let { return it }
        }
        return narrowed.firstOrNull()
    }

    fun findMmprojForPath(ctx: Context, backbonePath: String): String {
        val bb = File(backbonePath)
        val all = mutableListOf<File>()
        bb.parentFile?.let { collectGguf(it, 0, all) }
        if (all.none { isMmproj(it.name) }) {
            for (d in scanDirectories(ctx)) collectGguf(d, 0, all)
        }
        val mmprojs = all.distinctBy { it.absolutePath }.filter { isMmproj(it.name) }
        return findBestMmproj(bb, mmprojs)?.absolutePath ?: ""
    }

    private fun isMmproj(name: String): Boolean =
        name.lowercase().startsWith("mmproj") || name.lowercase().contains("-mmproj")

    private fun collectGguf(dir: File, depth: Int, out: MutableList<File>) {
        if (depth > 2) return
        val files = dir.listFiles() ?: return
        for (f in files) {
            if (f.isDirectory) {
                if (!f.name.startsWith(".")) collectGguf(f, depth + 1, out)
            } else if (f.isFile && f.name.endsWith(".gguf", ignoreCase = true) && f.length() > 1024L * 1024L) {
                out.add(f)
            }
        }
    }
}
