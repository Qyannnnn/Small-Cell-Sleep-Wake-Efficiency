// FYP: 5G-LENA Connectivity Test
// Goal: 1 gNB + 1 UE + 1 remote host with downlink UDP traffic.
// This test is separate from the verified ASM environment.

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FypNrConnectivityTest");

int
main(int argc, char* argv[])
{
    // Step 1: Create one 5G base station (gNB)
    NodeContainer gnbNodes;
    gnbNodes.Create(1);

    // Step 2: Create one user equipment (UE)
    NodeContainer ueNodes;
    ueNodes.Create(1);

    // Step 3: Set fixed positions for both nodes
    MobilityHelper mobility;
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");

    mobility.Install(gnbNodes);
    mobility.Install(ueNodes);

    // Place the gNB at (0, 0, 10) metres
    gnbNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(
        Vector(0.0, 0.0, 10.0));

    // Place the UE at (20, 0, 1.5) metres
    ueNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(
        Vector(20.0, 0.0, 1.5));

    std::cout << "Created 1 gNB and 1 UE." << std::endl;

        // Step 4: Create the 5G-LENA helpers
    Ptr<NrPointToPointEpcHelper> epcHelper =
        CreateObject<NrPointToPointEpcHelper>();

    Ptr<IdealBeamformingHelper> beamformingHelper =
        CreateObject<IdealBeamformingHelper>();

    Ptr<NrHelper> nrHelper =
        CreateObject<NrHelper>();

    // Connect the helpers together
    nrHelper->SetBeamformingHelper(beamformingHelper);
    nrHelper->SetEpcHelper(epcHelper);

    std::cout << "5G-LENA helpers created." << std::endl;

        // Step 5: Configure one NR operating band
    const double centralFrequency = 3.5e9; // 3.5 GHz
    const double bandwidth = 20e6;         // 20 MHz
    const uint8_t numCcPerBand = 1;

    // Create the frequency band and its bandwidth part
    CcBwpCreator ccBwpCreator;

    CcBwpCreator::SimpleOperationBandConf bandConf(
        centralFrequency,
        bandwidth,
        numCcPerBand,
        BandwidthPartInfo::UMi_StreetCanyon);

    OperationBandInfo band =
        ccBwpCreator.CreateOperationBandContiguousCc(bandConf);

    // Initialize the radio channel and propagation models
    nrHelper->InitializeOperationBand(&band);

    // Obtain the bandwidth parts for device installation
    BandwidthPartInfoPtrVector allBwps =
        CcBwpCreator::GetAllBwps({band});

    std::cout << "NR operating band initialized: 3.5 GHz, 20 MHz."
              << std::endl;

        // Step 6: Install NR radio devices on the gNB and UE
    NetDeviceContainer gnbNetDev =
        nrHelper->InstallGnbDevice(gnbNodes, allBwps);

    NetDeviceContainer ueNetDev =
        nrHelper->InstallUeDevice(ueNodes, allBwps);

    // Configure the gNB radio parameters
    nrHelper->GetGnbPhy(gnbNetDev.Get(0), 0)
        ->SetAttribute("Numerology", UintegerValue(1));

    nrHelper->GetGnbPhy(gnbNetDev.Get(0), 0)
        ->SetAttribute("TxPower", DoubleValue(23.0));

    // Apply the device configuration
    DynamicCast<NrGnbNetDevice>(gnbNetDev.Get(0))->UpdateConfig();
    DynamicCast<NrUeNetDevice>(ueNetDev.Get(0))->UpdateConfig();

    std::cout << "NR devices installed successfully." << std::endl;

    // Create a remote host to send traffic to the UE.
    Ptr<Node> pgw = epcHelper->GetPgwNode();

    NodeContainer remoteHostContainer;
    remoteHostContainer.Create(1);

    Ptr<Node> remoteHost = remoteHostContainer.Get(0);

    InternetStackHelper internet;
    internet.Install(remoteHostContainer);

    // Connect the remote host to the 5G core network.
    PointToPointHelper p2ph;
    p2ph.SetDeviceAttribute("DataRate", DataRateValue(DataRate("100Gb/s")));
    p2ph.SetChannelAttribute("Delay", TimeValue(MilliSeconds(1)));

    NetDeviceContainer internetDevices = p2ph.Install(pgw, remoteHost);

    Ipv4AddressHelper ipv4h;
    ipv4h.SetBase("1.0.0.0", "255.0.0.0");

    Ipv4InterfaceContainer internetIpIfaces =
        ipv4h.Assign(internetDevices);

    std::cout << "Remote host connected to the 5G core network." << std::endl;

    // Configure the remote host route to the UE network.
    Ipv4StaticRoutingHelper ipv4RoutingHelper;

    Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(
            remoteHost->GetObject<Ipv4>());

    remoteHostStaticRouting->AddNetworkRouteTo(
        Ipv4Address("7.0.0.0"),
        Ipv4Mask("255.0.0.0"),
        1);

    std::cout << "Remote host routing configured." << std::endl;

    // Install the Internet protocol stack on the UE.
    internet.Install(ueNodes);

    // Assign an IP address to the UE through the 5G core.
    Ipv4InterfaceContainer ueIpIface =
        epcHelper->AssignUeIpv4Address(ueNetDev);

    // Configure the UE's default route through the 5G core.
    Ptr<Ipv4StaticRouting> ueStaticRouting =
        ipv4RoutingHelper.GetStaticRouting(
            ueNodes.Get(0)->GetObject<Ipv4>());

    ueStaticRouting->SetDefaultRoute(
        epcHelper->GetUeDefaultGatewayAddress(),
        1);

    std::cout << "UE IP address: "
            << ueIpIface.GetAddress(0)
            << std::endl;

    // Attach the UE to the nearest gNB.
    nrHelper->AttachToClosestEnb(ueNetDev, gnbNetDev);

    std::cout << "UE attached to the gNB." << std::endl;

    // Install a UDP server on the UE to receive downlink packets.
    uint16_t port = 1234;

    UdpServerHelper udpServer(port);
    ApplicationContainer serverApps = udpServer.Install(ueNodes.Get(0));

    serverApps.Start(Seconds(0.5));
    serverApps.Stop(Seconds(5.0));

    std::cout << "UDP server installed on UE." << std::endl;

    // Install a UDP client on the remote host to send packets to the UE.
    UdpClientHelper udpClient(ueIpIface.GetAddress(0), port);

    udpClient.SetAttribute("MaxPackets", UintegerValue(100));
    udpClient.SetAttribute("Interval", TimeValue(MilliSeconds(10)));
    udpClient.SetAttribute("PacketSize", UintegerValue(100));

    ApplicationContainer clientApps = udpClient.Install(remoteHost);

    clientApps.Start(Seconds(1.0));
    clientApps.Stop(Seconds(5.0));

    std::cout << "UDP client installed on remote host." << std::endl;

    // Run the 5G simulation.
    Simulator::Stop(Seconds(5.0));
    Simulator::Run();

    // Check how many UDP packets reached the UE.
    Ptr<UdpServer> server =
        DynamicCast<UdpServer>(serverApps.Get(0));

    uint64_t receivedPackets = server->GetReceived();

    std::cout << "UDP packets sent: 100" << std::endl;
    std::cout << "UDP packets received: "
            << receivedPackets << std::endl;

    if (receivedPackets > 0)
    {
        std::cout << "PASS: 5G NR downlink connectivity works!"
                << std::endl;
    }
    else
    {
        std::cout << "FAIL: No UDP packets received."
                << std::endl;
    }

    // Clean up the simulation.
    Simulator::Destroy();

    return 0;
}