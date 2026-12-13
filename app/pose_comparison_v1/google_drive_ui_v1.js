export function driveByteLabel(value) {
  if (!Number.isFinite(value) || value < 0) return '—';
  if (value < 1024) return `${Math.round(value)} B`;
  const units=['KB','MB','GB','TB']; let number=value/1024,index=0;
  while(number>=1024&&index<units.length-1){number/=1024;index++;}
  return `${number.toLocaleString('tr-TR',{maximumFractionDigits:1})} ${units[index]}`;
}

export function createVideoSourceController({onComputer,onDrive}) {
  const $=id=>document.getElementById(id),dialog=$('upload-source-dialog');
  $('upload-trigger').addEventListener('click',()=>{if(!dialog.open)dialog.showModal();});
  $('upload-source-close').addEventListener('click',()=>dialog.close());
  $('upload-source-computer').addEventListener('click',()=>{dialog.close();onComputer();});
  $('upload-source-drive').addEventListener('click',()=>{dialog.close();void onDrive();});
}

export function createDriveImportController({api,toast,onImported}) {
  const $=id=>document.getElementById(id),dialog=$('drive-import-dialog');
  const activeStates=new Set(['awaiting_authorization','downloading']);
  let current=null,pending=false,refreshing=false,timer=null,refreshError=false,mutationVersion=0,announced=new Set();
  function error(message,transient=false){refreshError=transient;$('drive-import-error').textContent=message;$('drive-import-error').hidden=!message;}
  function render(data){
    current=data;const active=activeStates.has(data.status),downloading=data.status==='downloading';
    const messages={idle:'Varsayılan tarayıcınızda Google hesabınızı ve eklenecek video veya ZIP dosyalarını seçebilirsiniz.',awaiting_authorization:'Varsayılan tarayıcınızda Google hesabınızı ve dosyalarınızı seçin. Pencereyi kapattıysanız Seçimi yeniden aç düğmesini kullanabilirsiniz.',downloading:data.message||'Seçtiğiniz dosyalar indiriliyor; ZIP içindeki videolar çıkarılıyor. Bu pencereyi kapatsanız da işlem devam eder.',completed:'Videolar listeye eklendi. Karşılaştırma veya anotasyon için seçebilirsiniz.',partial:'Bazı videolar eklendi; aktarılamayan dosyaların açıklamasını kontrol edin.',error:data.message||'Drive işlemi tamamlanamadı.',cancelled:'Drive işlemi durduruldu. Daha önce eklenen videolar korunuyor.'};
    const unavailable=data.configuration_source==='invalid_publisher'?'Bu sürümün Google Drive bağlantısında bir uygulama ayarı hatası var. Kendi hesabınızda değişiklik yapmanız gerekmiyor; güncel sürüm için yayıncıyla iletişime geçin.':'Bu sürümün Google Drive bağlantısı henüz yayıncı tarafından etkinleştirilmemiş. Kendi hesabınızda bir uygulama ayarı yapmanız gerekmiyor; güncel sürüm için yayıncıyla iletişime geçin.';
    $('drive-import-message').textContent=data.configured?(messages[data.status]||data.message||'Drive durumu alınıyor.'):unavailable;
    $('drive-import-start').disabled=!data.configured||downloading||pending;
    $('drive-import-start').textContent=data.status==='awaiting_authorization'?'Seçimi yeniden aç':'Drive’dan dosya seç';
    $('drive-import-cancel').hidden=!active;$('drive-import-cancel').disabled=pending;
    const importStatus=$('upload-import-status');
    importStatus.hidden=!active;
    importStatus.textContent=downloading?`Drive: ${data.processed_files||0}/${data.total_files||'—'} dosya işlendi · ${(data.imported||[]).length} video eklendi.`:active?'Google Drive’da dosya seçimi bekleniyor.':'';
    $('drive-import-progress').hidden=!downloading;
    const done=data.bytes_downloaded||0,total=data.bytes_total;
    $('drive-import-file').textContent=`${data.current_name||'Video'} · ${data.processed_files||0}/${data.total_files||'—'} dosya`;
    $('drive-import-bytes').textContent=total?`${driveByteLabel(done)} / ${driveByteLabel(total)}`:driveByteLabel(done);
    $('drive-import-progress').classList.toggle('is-indeterminate',!total);
    const fraction=total?Math.min(100,100*done/total):null,track=$('drive-import-track');
    if(fraction==null)track.removeAttribute('aria-valuenow');else track.setAttribute('aria-valuenow',String(Math.round(fraction)));
    track.setAttribute('aria-valuetext',$('drive-import-bytes').textContent);$('drive-import-fill').style.width=`${fraction||0}%`;
    const list=$('drive-import-files');list.replaceChildren();
    for(const item of data.imported||[]){const li=document.createElement('li');li.textContent=`${item.name} · Eklendi`;list.append(li);}
    for(const item of data.errors||[]){const li=document.createElement('li');li.textContent=typeof item==='string'?item:item.message||item.error||'Bir dosya aktarılamadı.';list.append(li);}
    if(active||dialog.open)startPolling();else stopPolling();
  }
  async function collectImports(data){
    const incoming=(data.imported||[]).filter(item=>!announced.has(item.video_id));if(!incoming.length)return;
    const result=await api('/api/drive/videos');const ids=incoming.map(item=>item.video_id);
    onImported(result.videos,ids);for(const id of ids)announced.add(id);
    toast(`${ids.length} Drive videosu listeye eklendi.`);
  }
  async function refresh(){
    if(refreshing)return;refreshing=true;const version=mutationVersion;
    try{const data=await api('/api/drive/status');if(version!==mutationVersion)return;if(refreshError)error('');render(data);await collectImports(data);}
    catch(exc){if(version!==mutationVersion)return;error(exc.status===404?'Drive bağlantısını kullanmak için yerel sunucuyu kapatıp yeniden başlatın.':`Drive durumu alınamadı: ${exc.message}`,true);}
    finally{refreshing=false;}
  }
  function startPolling(){if(!timer)timer=setInterval(refresh,1500);}
  function stopPolling(){clearInterval(timer);timer=null;}
  async function start(){
    if(pending||!current?.configured||current.status==='downloading')return;
    // Google's Desktop Picker must run in the user's system browser. Embedded
    // webviews are unsupported; popup.closed is also unreliable across COOP.
    const restart=current.status==='awaiting_authorization';
    pending=true;mutationVersion++;error('');if(current)render(current);
    let authorizationStarted=false;
    try{
      if(restart)render(await api('/api/drive/cancel',{}));
      const data=await api('/api/drive/start',{open_browser:true});authorizationStarted=true;
      if(!data.browser_opened)throw new Error('Varsayılan tarayıcı açılamadı. Tarayıcı ayarlarınızı kontrol edip tekrar deneyin.');
      // Ask for fresh state even when an older background status request is
      // still in flight; that older response must not overwrite this action.
      const state=await api('/api/drive/status');render(state);await collectImports(state);
    }catch(exc){
      if(authorizationStarted){try{render(await api('/api/drive/cancel',{}));}catch{}}
      error(exc.message);
    }finally{pending=false;if(current)render(current);}
  }
  async function open({autoStart=false}={}){
    error('');if(!dialog.open)dialog.showModal();
    if(autoStart&&current?.configured&&!activeStates.has(current.status))return start();
    await refresh();
    if(autoStart&&current?.configured&&!activeStates.has(current.status))return start();
  }
  $('drive-import-close').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>{if(!activeStates.has(current?.status))stopPolling();});
  $('drive-import-start').addEventListener('click',()=>start());
  $('drive-import-cancel').addEventListener('click',async()=>{
    if(pending)return;pending=true;mutationVersion++;error('');
    try{render(await api('/api/drive/cancel',{}));}catch(exc){error(exc.message);}finally{pending=false;if(current)render(current);}
  });
  return {refresh,open};
}
