$f = 'e:\编程\应用\app\app\templates\base_pc.html'
$c = [System.IO.File]::ReadAllText($f, [System.Text.Encoding]::UTF8)

$old1 = @"
    function openAIChat() {
      if (aiChatOpen) return;
      aiChatOpen = true;
      
      updateAIModelSelect();
      const chatHtml = `@

$new1 = @"
    function openAIChat() {
      if (aiChatOpen) return;
      aiChatOpen = true;

      const panel = document.getElementById('ai-chat-panel');
      const mainContent = document.querySelector('.main-content');
      panel.classList.add('open');
      if (mainContent) mainContent.classList.add('with-ai-panel');

      updateAIModelSelect();

      const messagesDiv = document.getElementById('ai-chat-messages');
      if (messagesDiv && messagesDiv.children.length === 0) {
        showWelcomeMessage();
      }

      setTimeout(() => { document.getElementById('ai-input')?.focus(); }, 400);
    }@

$old2 = @"
    function closeAIChat() {
      aiChatOpen = false;
      const modal = document.getElementById('ai-chat-modal');
      if (modal) modal.remove;
    }@

$new2 = @"
    function closeAIChat() {
      aiChatOpen = false;
      const panel = document.getElementById('ai-chat-panel');
      const mainContent = document.querySelector('.main-content');
      if (panel) panel.classList.remove('open');
      if (mainContent) mainContent.classList.remove('with-ai-panel');
    }

    function showWelcomeMessage() {
      const messagesDiv = document.getElementById('ai-chat-messages');
      if (!messagesDiv) return;
      const pageContext = detectCurrentPage();
      messagesDiv.innerHTML = '<div style="display:flex;gap:10px;align-items:flex-start"><div style="width:30px;height:30px;background:linear-gradient(135deg,#D4A853,#8B7355);border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0"><span style="color:white;font-size:13px;font-weight:bold">L</span></div><div style="background:#FFF;border:1px solid #F2EDE0;padding:12px 16px;border-radius:12px 12px 12px 4px;max-width:100%;font-size:13px;color:#2D2518;line-height:1.7">Hi! I am <span style="color:#D4A853;font-weight:600">Xiao Ling</span>, your AI assistant!<br><br>Current page: <strong>' + pageContext.name + '</strong>' + (pageContext.hint ? '<br>' + pageContext.hint : '') + '<br><br>I can help you:<br>- Analyze results<br>- Fill in parameters<br>- Give suggestions<br>- View usage</div></div>';
    }

    function detectCurrentPage() {
      var path = window.location.pathname;
      if (path.indexOf('feature1') >= 0) return { name: 'Sand/Stone ID', hint: '' };
      if (path.indexOf('feature2') >= 0) return { name: 'Cement Prediction', hint: '' };
      if (path.indexOf('feature3') >= 0) return { name: 'Concrete Prediction', hint: '' };
      if (path.indexOf('production') >= 0) return { name: 'Production', hint: '' };
      if (path.indexOf('optimize') >= 0) return { name: 'Optimization', hint: '' };
      if (path.indexOf('admin') >= 0) return { name: 'Admin', hint: '' };
      return { name: 'Home', hint: '' };
    }@

$count = 0
if ($c.Contains($old1)) {
    $c = $c.Replace($old1, $new1)
    $count++
    Write-Host 'OK: openAIChat'
} else { Write-Host 'SKIP: openAIChat not found' }

if ($c.Contains($old2)) {
    $c = $c.Replace($old2, $new2)
    $count++
    Write-Host 'OK: closeAIChat'
} else { Write-Host 'SKIP: closeAIChat not found' }

[System.IO.File]::WriteAllText($f, $c, (New-Object System.Text.UTF8Encoding $false))
Write-Host "Done! $count replacements"
