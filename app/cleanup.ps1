$f = 'e:\编程\应用\app\app\templates\base_pc.html'
$c = [System.IO.File]::ReadAllText($f, [System.Text.Encoding]::UTF8)

# Find and remove the big block of leftover HTML between showAIError declarations
$pattern = 'function showAIError\(message, type\) \{\s*type = type \|\| ''error'';\s*const messagesDiv = document\.getElementById\(''ai-chat-messages''\);\s*if \(!messagesDiv\) return;'

# Check if there's duplicate/broken content
$idx1 = $c.IndexOf('function showAIError(message, type) {')
if ($idx1 -ge 0) {
    # Find second occurrence
    $idx2 = $c.IndexOf('function showAIError(message, type) {', $idx1 + 1)
    if ($idx2 -gt $idx1) {
        # Get text between first and second occurrence
        $between = $c.Substring($idx1, $idx2 - $idx1)
        # If it contains leftover HTML (not valid JS), remove it
        if ($between.Contains('padding: 16px 20px') -or $between.Contains('ai-chat-input')) {
            Write-Host "Found broken block between two showAIError, length: $($between.Length)"
            # Find where the actual function body should start
            $bodyStart = $c.IndexOf('type = type ||', $idx1)
            if ($bodyStart -gt 0) {
                # Keep only from idx1 to bodyStart, then skip to idx2
                $before = $c.Substring(0, $idx1)
                $after = $c.Substring($idx2)
                $c = $before + $after
                [System.IO.File]::WriteAllText($f, $c, (New-Object System.Text.UTF8Encoding $false))
                Write-Host "OK: removed broken block"
            }
        } else {
            Write-Host "No broken block found between showAIError occurrences"
        }
    }
}

# Also check for any remaining ai-chat-modal references
$count = ([regex]::Matches($c, 'ai-chat-modal')).Count
Write-Host "Remaining ai-chat-modal refs: $count"
$count2 = ([regex]::Matches($c, 'chatHtml')).Count
Write-Host "Remaining chatHtml refs: $count2"
