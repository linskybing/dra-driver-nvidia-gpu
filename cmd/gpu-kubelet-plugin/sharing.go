/*
Copyright The Kubernetes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"text/template"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/util/yaml"
	"k8s.io/client-go/util/retry"
	"k8s.io/klog/v2"
	"k8s.io/mount-utils"

	cdiapi "tags.cncf.io/container-device-interface/pkg/cdi"
	cdispec "tags.cncf.io/container-device-interface/specs-go"

	configapi "sigs.k8s.io/dra-driver-nvidia-gpu/api/nvidia.com/resource/v1beta1"
	"sigs.k8s.io/dra-driver-nvidia-gpu/pkg/featuregates"
)

const (
	MpsControlFilesDirName       = "mps"
	MpsControlDaemonTemplatePath = "/templates/mps-control-daemon.tmpl.yaml"
	MpsControlDaemonNameFmt      = "mps-control-daemon-%v" // Fill with the daemon ID
	MpsDefaultShmMountPath       = "/dev/shm"
	MpsConfigHashAnnotation      = DriverName + "/mps-config-hash"

	// driverRootMountDir is the directory where the driver root is mounted inside the kubelet plugin container.
	driverRootMountDir = "/driver-root"

	// procMeminfoPath is the file the kernel exposes memory statistics through.
	procMeminfoPath = "/proc/meminfo"
)

// fileChecker checks whether a file exists at the given path.
type fileChecker interface {
	Stat(path string) error
}

type osFileChecker struct{}

func (osFileChecker) Stat(path string) error {
	_, err := os.Stat(path)
	return err
}

type TimeSlicingManager struct {
	nvdevlib *deviceLib
}

type MpsManager struct {
	config           *Config
	controlFilesRoot string
	hostDriverRoot   string
	templatePath     string

	nvdevlib *deviceLib
}

type MpsControlDaemon struct {
	id        string
	nodeName  string
	namespace string
	name      string
	rootDir   string
	pipeDir   string
	shmDir    string
	logDir    string
	devices   UUIDProvider
	manager   *MpsManager
}

type MpsControlDaemonTemplateData struct {
	NodeName                        string
	MpsControlDaemonNamespace       string
	MpsControlDaemonName            string
	CUDA_VISIBLE_DEVICES            string //nolint:stylecheck
	DefaultActiveThreadPercentage   string
	DefaultPinnedDeviceMemoryLimits map[string]string
	MultiUser                       bool
	NvidiaDriverRoot                string
	MpsShmDirectory                 string
	MpsPipeDirectory                string
	MpsLogDirectory                 string
	MpsImageName                    string
	MpsImagePullPolicy              string
	MpsImagePullSecretNames         []string
	ServiceAccountName              string
	FeatureGates                    map[string]bool
	MpsShmMountPath                 string
}

// setMpsShmMountPath returns the container path at which the MPS shm should be mounted in the MPS control daemon pod.
// If <driverRootMountDir>/dev/shm exists, the MPS daemon runs inside a chroot and shm must be mounted there.
// Otherwise (e.g. GKE COS) the daemon runs directly in the container namespace and expects /dev/shm.
func setMpsShmMountPath(checker fileChecker) string {
	chrootShmPath := filepath.Join(driverRootMountDir, "dev", "shm")
	if checker.Stat(chrootShmPath) == nil {
		return chrootShmPath
	}
	return MpsDefaultShmMountPath
}

func NewTimeSlicingManager(deviceLib *deviceLib) *TimeSlicingManager {
	return &TimeSlicingManager{
		nvdevlib: deviceLib,
	}
}

// `uuids` must be full-GPU (non-MIG) UUIDs. The caller must ensure that.
func (t *TimeSlicingManager) SetTimeSlice(uuids []string, config *configapi.TimeSlicingConfig) error {
	// Set the compute mode of the GPU to DEFAULT.
	err := t.nvdevlib.setComputeMode(uuids, "DEFAULT")
	if err != nil {
		return fmt.Errorf("error setting compute mode: %w", err)
	}

	// Set the time slice based on the config provided.
	err = t.nvdevlib.setTimeSlice(uuids, config.Interval.Int())
	if err != nil {
		return fmt.Errorf("error setting time slice: %w", err)
	}

	return nil
}

func NewMpsManager(config *Config, deviceLib *deviceLib, hostDriverRoot, templatePath string) *MpsManager {
	controlFilesRoot := filepath.Join(config.DriverPluginPath(), MpsControlFilesDirName)

	return &MpsManager{
		controlFilesRoot: controlFilesRoot,
		hostDriverRoot:   hostDriverRoot,
		templatePath:     templatePath,
		config:           config,
		nvdevlib:         deviceLib,
	}
}

func (m *MpsManager) NewMpsControlDaemon(id string, devices UUIDProvider) *MpsControlDaemon {
	return &MpsControlDaemon{
		id:        id,
		nodeName:  m.config.flags.nodeName,
		namespace: m.config.flags.namespace,
		name:      fmt.Sprintf(MpsControlDaemonNameFmt, id),
		rootDir:   fmt.Sprintf("%s/%s", m.controlFilesRoot, id),
		pipeDir:   fmt.Sprintf("%s/%s/%s", m.controlFilesRoot, id, "pipe"),
		shmDir:    fmt.Sprintf("%s/%s/%s", m.controlFilesRoot, id, "shm"),
		logDir:    fmt.Sprintf("%s/%s/%s", m.controlFilesRoot, id, "log"),
		devices:   devices,
		manager:   m,
	}
}

func (m *MpsManager) GetMpsControlDaemonID(claimUID string, devices UUIDProvider) string {
	combined := strings.Join(devices.UUIDs(), ",")
	hash := sha256.Sum256([]byte(combined))
	return fmt.Sprintf("%s-%s", claimUID, hex.EncodeToString(hash[:])[:5])
}

// SharedMpsControlDaemonID returns the ID of the MPS control daemon that all
// claims on one device share when consumable shares is enabled. It is
// derived from the node and device only, so every claim finds the same daemon.
func (m *MpsManager) SharedMpsControlDaemonID(deviceUUID string) string {
	hash := sha256.Sum256([]byte(m.config.flags.nodeName + "/" + deviceUUID))
	return "shared-" + hex.EncodeToString(hash[:])[:16]
}

// DeleteNodeControlDaemons deletes all MPS control daemons of this node. Call
// it when the checkpoint is reset: no claim references these daemons anymore,
// and after a reboot their host state (tmpfs mount, compute mode) is gone.
func (m *MpsManager) DeleteNodeControlDaemons(ctx context.Context) error {
	deployments, err := m.config.clientsets.Core.AppsV1().Deployments(m.config.flags.namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return fmt.Errorf("failed to list deployments: %w", err)
	}

	prefix := fmt.Sprintf(MpsControlDaemonNameFmt, "")
	deletePolicy := metav1.DeletePropagationForeground
	for _, d := range deployments.Items {
		if !strings.HasPrefix(d.Name, prefix) || d.Spec.Template.Spec.NodeName != m.config.flags.nodeName {
			continue
		}
		klog.Infof("Deleting stale MPS control daemon %s", d.Name)
		err := m.config.clientsets.Core.AppsV1().Deployments(d.Namespace).Delete(ctx, d.Name, metav1.DeleteOptions{PropagationPolicy: &deletePolicy})
		if err != nil && !errors.IsNotFound(err) {
			return fmt.Errorf("failed to delete deployment %s: %w", d.Name, err)
		}
	}
	return nil
}

// mpsConfigHash identifies the MPS settings a control daemon was started with.
func mpsConfigHash(config *configapi.MpsConfig) (string, error) {
	data, err := json.Marshal(config)
	if err != nil {
		return "", fmt.Errorf("error marshalling MPS config: %w", err)
	}
	hash := sha256.Sum256(data)
	return hex.EncodeToString(hash[:]), nil
}

func (m *MpsManager) IsControlDaemonStopped(ctx context.Context, id string) (bool, error) {
	name := fmt.Sprintf(MpsControlDaemonNameFmt, id)
	_, err := m.config.clientsets.Core.AppsV1().Deployments(m.config.flags.namespace).Get(ctx, name, metav1.GetOptions{})
	if errors.IsNotFound(err) {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("failed to get deployment: %w", err)
	}
	return false, nil
}

// mpsDaemonDeletionTimeout bounds how long Start() waits for a terminating
// daemon; Prepare() calls are serialized, so other claims wait as well.
var mpsDaemonDeletionTimeout = 30 * time.Second

func (m *MpsControlDaemon) waitForDeploymentDeleted(ctx context.Context) error {
	return wait.PollUntilContextTimeout(ctx, 500*time.Millisecond, mpsDaemonDeletionTimeout, true, func(ctx context.Context) (bool, error) {
		_, err := m.manager.config.clientsets.Core.AppsV1().Deployments(m.namespace).Get(ctx, m.name, metav1.GetOptions{})
		// Keep polling through transient API errors until the timeout.
		return errors.IsNotFound(err), nil
	})
}

func (m *MpsControlDaemon) GetID() string {
	return m.id
}

func (m *MpsControlDaemon) Start(ctx context.Context, config *configapi.MpsConfig) error {
	configHash, err := mpsConfigHash(config)
	if err != nil {
		return err
	}

	existing, err := m.manager.config.clientsets.Core.AppsV1().Deployments(m.namespace).Get(ctx, m.name, metav1.GetOptions{})
	switch {
	case errors.IsNotFound(err):
	case err != nil:
		return fmt.Errorf("failed to get deployment: %w", err)
	case existing.DeletionTimestamp != nil:
		// The last claim on the device just stopped this daemon. Wait for it
		// here: the kubelet would only retry the claim about a minute later.
		if err := m.waitForDeploymentDeleted(ctx); err != nil {
			return fmt.Errorf("MPS control daemon %s is terminating: %w", m.name, err)
		}
	case existing.Annotations[MpsConfigHashAnnotation] != "" && existing.Annotations[MpsConfigHashAnnotation] != configHash:
		// Daemons created before this annotation existed carry no hash.
		return fmt.Errorf("MPS control daemon %s is running with a different MPS configuration", m.name)
	default:
		return nil
	}

	klog.Infof("Starting MPS control daemon for '%v', with settings: %+v", m.id, config)

	deviceUUIDs := m.devices.UUIDs()

	templateData := MpsControlDaemonTemplateData{
		NodeName:                        m.nodeName,
		MpsControlDaemonNamespace:       m.namespace,
		MpsControlDaemonName:            m.name,
		CUDA_VISIBLE_DEVICES:            strings.Join(deviceUUIDs, ","),
		DefaultActiveThreadPercentage:   "",
		DefaultPinnedDeviceMemoryLimits: nil,
		MultiUser:                       false,
		NvidiaDriverRoot:                m.manager.hostDriverRoot,
		MpsShmDirectory:                 m.shmDir,
		MpsPipeDirectory:                m.pipeDir,
		MpsLogDirectory:                 m.logDir,
		MpsImageName:                    m.manager.config.flags.imageName,
		MpsImagePullPolicy:              m.manager.config.imagePullPolicy,
		MpsImagePullSecretNames:         m.manager.config.imagePullSecretNames,
		ServiceAccountName:              m.manager.config.flags.serviceAccountName,
		FeatureGates:                    featuregates.ToMap(),
		MpsShmMountPath:                 setMpsShmMountPath(osFileChecker{}),
	}

	if config != nil && config.DefaultActiveThreadPercentage != nil {
		templateData.DefaultActiveThreadPercentage = fmt.Sprintf("%d", *config.DefaultActiveThreadPercentage)
	}

	if config != nil {
		limits, err := config.DefaultPerDevicePinnedMemoryLimit.Normalize(deviceUUIDs, config.DefaultPinnedDeviceMemoryLimit)
		if err != nil {
			return fmt.Errorf("error transforming DefaultPerDevicePinnedMemoryLimit into string: %w", err)
		}
		templateData.DefaultPinnedDeviceMemoryLimits = limits
	}

	if config != nil && config.MultiUser != nil {
		templateData.MultiUser = *config.MultiUser
		if templateData.MultiUser {
			// multiuser mode requires architecture to be volta or newer
			if err := ensureCapability(m.manager.nvdevlib.gpuInfosByUUID, m.devices.GpuUUIDs(), voltaCudaComputeCapability); err != nil {
				return fmt.Errorf("multiuser mode was requested but is not supported: %w", err)
			}
		}
	}

	deployment, err := renderMpsControlDaemonDeployment(m.manager.templatePath, templateData)
	if err != nil {
		return err
	}
	metav1.SetMetaDataAnnotation(&deployment.ObjectMeta, MpsConfigHashAnnotation, configHash)

	err = os.MkdirAll(m.shmDir, 0755)
	if err != nil {
		return fmt.Errorf("error creating directory %v: %w", m.shmDir, err)
	}

	err = os.MkdirAll(m.pipeDir, 0755)
	if err != nil {
		return fmt.Errorf("error creating directory %v: %w", m.pipeDir, err)
	}

	err = os.MkdirAll(m.logDir, 0755)
	if err != nil {
		return fmt.Errorf("error creating directory %v: %w", m.logDir, err)
	}

	mountExecutable, err := exec.LookPath("mount")
	if err != nil {
		return fmt.Errorf("error finding 'mount' executable: %w", err)
	}

	mounter := mount.New(mountExecutable)
	sizeArg := fmt.Sprintf("size=%v", getDefaultShmSize(procMeminfoPath))
	mountOptions := []string{"rw", "nosuid", "nodev", "noexec", "relatime", sizeArg}
	err = mounter.Mount("shm", m.shmDir, "tmpfs", mountOptions)
	if err != nil {
		return fmt.Errorf("error mounting %v as tmpfs: %w", m.shmDir, err)
	}

	err = m.manager.nvdevlib.setComputeMode(m.devices.GpuUUIDs(), "EXCLUSIVE_PROCESS")
	if err != nil {
		return fmt.Errorf("error setting compute mode: %w", err)
	}

	_, err = m.manager.config.clientsets.Core.AppsV1().Deployments(m.namespace).Create(ctx, deployment, metav1.CreateOptions{})
	if errors.IsAlreadyExists(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("failed to create deployment: %w", err)
	}

	return nil
}

func renderMpsControlDaemonDeployment(templatePath string, templateData MpsControlDaemonTemplateData) (*appsv1.Deployment, error) {
	tmpl, err := template.ParseFiles(templatePath)
	if err != nil {
		return nil, fmt.Errorf("failed to parse template file: %w", err)
	}

	var deploymentYaml bytes.Buffer
	if err := tmpl.Execute(&deploymentYaml, templateData); err != nil {
		return nil, fmt.Errorf("failed to execute template: %w", err)
	}

	var unstructuredObj unstructured.Unstructured
	err = yaml.Unmarshal(deploymentYaml.Bytes(), &unstructuredObj)
	if err != nil {
		return nil, fmt.Errorf("failed to unmarshal yaml: %w", err)
	}

	var deployment appsv1.Deployment
	err = runtime.DefaultUnstructuredConverter.FromUnstructured(unstructuredObj.UnstructuredContent(), &deployment)
	if err != nil {
		return nil, fmt.Errorf("failed to convert unstructured data to typed object: %w", err)
	}

	return &deployment, nil
}

func (m *MpsControlDaemon) AssertReady(ctx context.Context) error {
	backoff := wait.Backoff{
		Duration: time.Second,
		Factor:   2,
		Jitter:   1,
		Steps:    4,
		Cap:      10 * time.Second,
	}

	return retry.OnError(
		backoff,
		func(error) bool {
			return true
		},
		func() error {
			deployment, err := m.manager.config.clientsets.Core.AppsV1().Deployments(m.namespace).Get(
				ctx,
				m.name,
				metav1.GetOptions{},
			)
			if err != nil {
				return fmt.Errorf("failed to get deployment: %w", err)
			}

			if deployment.Status.ReadyReplicas != 1 {
				return fmt.Errorf("waiting for MPS control daemon to come online")
			}

			selector := deployment.Spec.Selector.MatchLabels

			pods, err := m.manager.config.clientsets.Core.CoreV1().Pods(m.namespace).List(
				ctx,
				metav1.ListOptions{
					LabelSelector: labels.Set(selector).AsSelector().String(),
				},
			)
			if err != nil {
				return fmt.Errorf("error listing pods from deployment: %w", err)
			}

			if len(pods.Items) != 1 {
				return fmt.Errorf("unexpected number of pods in deployment: %v", len(pods.Items))
			}

			if len(pods.Items[0].Status.ContainerStatuses) != 1 {
				return fmt.Errorf("unexpected number of container statuses in pod")
			}

			if !pods.Items[0].Status.ContainerStatuses[0].Ready {
				return fmt.Errorf("control daemon not yet ready")
			}

			return nil
		},
	)
}

// mpsClientLimitEdits turns the capacity that an allocation result consumes on
// a shared device into MPS client limits, so that the quota the scheduler
// accounts for also applies on the GPU. Client limits can only lower the
// daemon's limits, and they apply to each process of the claim's containers.
// sharesOption is the --consumable-shares value; only a share count publishes
// "shares".
func mpsClientLimitEdits(result *resourceapi.DeviceRequestAllocationResult, uuid string, sharesOption string) (*cdiapi.ContainerEdits, error) {
	var env []string

	if memory, ok := result.ConsumedCapacity["memory"]; ok && memory.Sign() > 0 {
		limits, err := configapi.MpsPerDevicePinnedMemoryLimit{uuid: memory}.Normalize([]string{uuid}, nil)
		if err != nil {
			return nil, fmt.Errorf("invalid consumed memory %s: %w", memory.String(), err)
		}
		env = append(env, fmt.Sprintf("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=%s=%s", uuid, limits[uuid]))
	}

	totalShares, err := strconv.ParseInt(strings.TrimSpace(sharesOption), 10, 64)
	if shares, ok := result.ConsumedCapacity["shares"]; ok && shares.Sign() > 0 && err == nil && totalShares > 0 {
		env = append(env, fmt.Sprintf("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=%d", max(1, shares.Value()*100/totalShares)))
	}

	return &cdiapi.ContainerEdits{ContainerEdits: &cdispec.ContainerEdits{Env: env}}, nil
}

func (m *MpsControlDaemon) GetCDIContainerEdits() *cdiapi.ContainerEdits {
	return &cdiapi.ContainerEdits{
		ContainerEdits: &cdispec.ContainerEdits{
			Env: []string{
				fmt.Sprintf("CUDA_MPS_PIPE_DIRECTORY=%s", "/tmp/nvidia-mps"),
			},
			Mounts: []*cdispec.Mount{
				{
					ContainerPath: "/dev/shm",
					HostPath:      m.shmDir,
					Options:       []string{"rw", "nosuid", "nodev", "bind"},
				},
				{
					ContainerPath: "/tmp/nvidia-mps",
					HostPath:      m.pipeDir,
					Options:       []string{"rw", "nosuid", "nodev", "bind"},
				},
			},
		},
	}
}

func (m *MpsControlDaemon) Stop(ctx context.Context) error {
	_, err := os.Stat(m.rootDir)
	if os.IsNotExist(err) {
		return nil
	}

	klog.Infof("Stopping MPS control daemon for '%v'", m.id)

	deletePolicy := metav1.DeletePropagationForeground
	deleteOptions := metav1.DeleteOptions{
		PropagationPolicy: &deletePolicy,
	}

	err = m.manager.config.clientsets.Core.AppsV1().Deployments(m.namespace).Delete(ctx, m.name, deleteOptions)
	if err != nil && !errors.IsNotFound(err) {
		return fmt.Errorf("failed to delete deployment: %w", err)
	}

	// Start() sets the compute mode of these GPUs to EXCLUSIVE_PROCESS as
	// required by MPS. Reset it back to DEFAULT here so the GPUs are not left
	// stuck in EXCLUSIVE_PROCESS after teardown.
	if err := m.manager.nvdevlib.setComputeMode(m.devices.GpuUUIDs(), "DEFAULT"); err != nil {
		return fmt.Errorf("error resetting compute mode to DEFAULT: %w", err)
	}

	mountExecutable, err := exec.LookPath("mount")
	if err != nil {
		return fmt.Errorf("error finding 'mount' executable: %w", err)
	}

	mounter := mount.New(mountExecutable)
	err = mount.CleanupMountPoint(m.shmDir, mounter, true)
	if err != nil {
		return fmt.Errorf("error unmounting %v: %w", m.shmDir, err)
	}

	err = os.RemoveAll(m.rootDir)
	if err != nil {
		return fmt.Errorf("error removing directory %v: %w", m.rootDir, err)
	}

	return nil
}

// getDefaultShmSize returns the default size for the tmpfs to be created.
// This reads meminfoPath (normally procMeminfoPath) to get the total memory to
// calculate this. If this fails a fallback size of 65536k is used.
func getDefaultShmSize(meminfoPath string) string {
	const fallbackSize = "65536k"

	meminfo, err := os.Open(meminfoPath)
	if err != nil {
		klog.ErrorS(err, "failed to open meminfo", "path", meminfoPath)
		return fallbackSize
	}
	defer func() {
		_ = meminfo.Close()
	}()

	scanner := bufio.NewScanner(meminfo)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "MemTotal:") {
			continue
		}

		parts := strings.SplitN(strings.TrimSpace(strings.TrimPrefix(line, "MemTotal:")), " ", 2)
		memTotal, err := strconv.Atoi(parts[0])
		if err != nil {
			klog.ErrorS(err, "could not convert MemTotal to an integer")
			return fallbackSize
		}

		var unit string
		if len(parts) == 2 {
			unit = string(parts[1][0])
		}

		return fmt.Sprintf("%d%s", memTotal/2, unit)
	}
	return fallbackSize
}
